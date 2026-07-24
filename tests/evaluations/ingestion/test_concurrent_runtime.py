import threading
import time
from pathlib import Path

import pytest

from src.evaluations.benchmarking.contracts import IngestionCaseResult
from src.evaluations.ingestion.concurrent_runtime import run_cases_concurrently
from src.evaluations.ingestion.errors import FatalIngestionRunError


def _result(case_id: str, *, processed: int = 1) -> IngestionCaseResult:
    return IngestionCaseResult(
        benchmark="test",
        case_id=case_id,
        output_dir=Path(case_id),
        processed_count=processed,
        skipped_count=1,
    )


def test_empty_case_list_returns_empty_summary():
    outcome = run_cases_concurrently(
        [],
        run_case=lambda *_: _result("unused"),
        max_workers=1,
        metrics={},
    )

    assert outcome.successful_results == ()
    assert outcome.summary.total_cases == 0
    assert outcome.summary.succeeded_cases == 0


def test_sequential_execution_uses_no_worker_id():
    calls = []

    def run_case(case, index, total, worker_id):
        calls.append((case, index, total, worker_id))
        return _result(case)

    outcome = run_cases_concurrently(
        ["a", "b"], run_case=run_case, max_workers=1, metrics={"x": 1}
    )

    assert calls == [("a", 1, 2, None), ("b", 2, 2, None)]
    assert outcome.summary.processed_interactions == 2
    assert outcome.summary.metrics == {"x": 1}


def test_concurrent_results_follow_input_order_not_completion_order():
    release_first = threading.Event()

    def run_case(case, _index, _total, _worker_id):
        if case == "first":
            release_first.wait(timeout=2)
        else:
            release_first.set()
        return _result(case)

    outcome = run_cases_concurrently(
        ["first", "second"], run_case=run_case, max_workers=2, metrics={}
    )

    assert [result.case_id for result in outcome.successful_results] == [
        "first",
        "second",
    ]


def test_worker_ids_are_reused_after_cases_finish():
    worker_ids = []
    lock = threading.Lock()

    def run_case(case, _index, _total, worker_id):
        with lock:
            worker_ids.append(worker_id)
        time.sleep(0.01)
        return _result(case)

    run_cases_concurrently(
        list("abcd"), run_case=run_case, max_workers=2, metrics={}
    )

    assert set(worker_ids) == {0, 1}
    assert len(worker_ids) == 4


def test_non_fail_fast_mode_counts_ordinary_failures():
    def run_case(case, _index, _total, _worker_id):
        if case == "bad":
            raise ValueError("temporary case failure")
        return _result(case)

    outcome = run_cases_concurrently(
        ["good", "bad", "also-good"],
        run_case=run_case,
        max_workers=2,
        metrics={},
        fail_fast=False,
    )

    assert outcome.summary.succeeded_cases == 2
    assert outcome.summary.failed_cases == 1


@pytest.mark.parametrize("workers", [1, 2])
def test_fatal_failure_aborts_the_run(workers):
    def run_case(case, _index, _total, _worker_id):
        if case == "fatal":
            raise FatalIngestionRunError("credentials rejected")
        return _result(case)

    with pytest.raises(FatalIngestionRunError, match="credentials rejected"):
        run_cases_concurrently(
            ["fatal", "other"],
            run_case=run_case,
            max_workers=workers,
            metrics={},
            fail_fast=False,
        )
