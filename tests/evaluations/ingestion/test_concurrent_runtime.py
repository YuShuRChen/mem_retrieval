from dataclasses import dataclass
import threading
import time
from pathlib import Path

import pytest

from src.evaluations.benchmarking.contracts import IngestionCaseResult
from src.evaluations.ingestion.concurrent_runtime import run_cases_concurrently
from src.evaluations.ingestion.errors import FatalIngestionRunError
from src.evaluations.ingestion.errors import is_fatal_ingestion_exception
from src.methods.tag_graph.ingestion.circuit_breaker import (
    CooperativeCancellationError,
    FatalRunError,
    StructuralFailureTracker,
)
from src.methods.tag_graph.ingestion.errors import StructuralResponseError
from src.methods.tag_graph.ingestion.stage_runner import IngestionStageRunner
from src.llm.errors import LLMAuthenticationError
from tests.methods.tag_graph.ingestion.test_helpers import ScriptedLLMClient


@dataclass(frozen=True)
class _Case:
    case_id: str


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
    assert outcome.case_failures == ()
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


def test_one_auth_source_with_four_workers_uses_dynamic_case_pickup():
    release_slow_workers = threading.Event()
    initial_workers_started = threading.Barrier(4)
    assignments = {}
    lock = threading.Lock()

    def run_case(case, _index, _total, worker_id):
        with lock:
            assignments[case] = worker_id
        if case in (0, 1, 2, 3):
            initial_workers_started.wait(timeout=2)
        if case in (1, 2, 3):
            assert release_slow_workers.wait(timeout=2)
        elif case == 7:
            release_slow_workers.set()
        return _result(str(case))

    run_cases_concurrently(
        list(range(8)),
        run_case=run_case,
        max_workers=4,
        metrics={},
    )

    assert set(assignments.values()) == {0, 1, 2, 3}
    fast_worker = assignments[0]
    assert [assignments[index] for index in (4, 5, 6, 7)] == [
        fast_worker,
    ] * 4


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
    assert outcome.summary.failed_case_ids == ("bad",)
    assert len(outcome.case_failures) == 1
    assert outcome.case_failures[0].case == "bad"
    assert isinstance(outcome.case_failures[0].error, ValueError)


def test_nonfatal_failure_returns_structured_record():
    good_case = _Case("good")
    bad_case = _Case("bad")
    failure_error = ValueError("temporary case failure")

    def run_case(case, _index, _total, _worker_id):
        if case is bad_case:
            raise failure_error
        return _result(case.case_id)

    outcome = run_cases_concurrently(
        [good_case, bad_case],
        run_case=run_case,
        max_workers=1,
        metrics={},
        fail_fast=False,
    )

    assert len(outcome.case_failures) == 1
    failure = outcome.case_failures[0]
    assert failure.input_index == 2
    assert failure.case_id == "bad"
    assert failure.case is bad_case
    assert failure.error is failure_error
    assert outcome.summary.failed_cases == 1
    assert outcome.summary.failed_case_ids == ("bad",)


def test_concurrent_failure_records_follow_input_order():
    release_first_failure = threading.Event()
    first_case = _Case("first")
    second_case = _Case("second")
    first_error = ValueError("first failure")
    second_error = RuntimeError("second failure")

    def run_case(case, _index, _total, _worker_id):
        if case is first_case:
            assert release_first_failure.wait(timeout=2)
            raise first_error
        release_first_failure.set()
        raise second_error

    outcome = run_cases_concurrently(
        [first_case, second_case],
        run_case=run_case,
        max_workers=2,
        metrics={},
        fail_fast=False,
    )

    assert [
        failure.case_id
        for failure in outcome.case_failures
    ] == ["first", "second"]
    assert [
        failure.input_index
        for failure in outcome.case_failures
    ] == [1, 2]
    assert outcome.case_failures[0].error is first_error
    assert outcome.case_failures[1].error is second_error


def test_successes_and_failures_are_both_input_ordered():
    cases = [
        _Case("success-1"),
        _Case("failure-1"),
        _Case("success-2"),
        _Case("failure-2"),
    ]
    errors = {
        "failure-1": ValueError("failure one"),
        "failure-2": RuntimeError("failure two"),
    }

    def run_case(case, _index, _total, _worker_id):
        if case.case_id in errors:
            raise errors[case.case_id]
        return _result(case.case_id)

    outcome = run_cases_concurrently(
        cases,
        run_case=run_case,
        max_workers=2,
        metrics={},
        fail_fast=False,
    )

    assert [
        result.case_id
        for result in outcome.successful_results
    ] == ["success-1", "success-2"]
    assert [
        failure.case_id
        for failure in outcome.case_failures
    ] == ["failure-1", "failure-2"]
    assert outcome.summary.total_cases == 4
    assert outcome.summary.succeeded_cases == 2
    assert outcome.summary.failed_cases == 2
    assert outcome.summary.failed_case_ids == (
        "failure-1",
        "failure-2",
    )


def test_failure_record_repr_hides_case_and_error_details():
    case = _Case("case-1")
    error = RuntimeError("secret provider detail")

    def run_case(*_args):
        raise error

    outcome = run_cases_concurrently(
        [case],
        run_case=run_case,
        max_workers=1,
        metrics={},
        fail_fast=False,
    )

    rendered = repr(outcome.case_failures[0])
    assert "case-1" in rendered
    assert "secret provider detail" not in rendered
    assert repr(case) not in rendered


def test_structural_case_failure_below_threshold_does_not_abort():
    attempted = []

    def run_case(case, _index, _total, _worker_id):
        attempted.append(case)
        if case == "case-1":
            raise StructuralResponseError("exhausted pruning validation")
        return _result(case)

    outcome = run_cases_concurrently(
        ["case-1", "case-2", "case-3"],
        run_case=run_case,
        max_workers=1,
        metrics={},
        fail_fast=False,
        is_fatal_exception=is_fatal_ingestion_exception,
    )

    assert attempted == ["case-1", "case-2", "case-3"]
    assert outcome.summary.succeeded_cases == 2
    assert outcome.summary.failed_cases == 1


def test_structural_threshold_breach_aborts():
    tracker = StructuralFailureTracker(failure_limit=3)
    attempted = []

    def run_case(case, _index, _total, _worker_id):
        attempted.append(case)
        if case != "success":
            tracker.record_structural_failure("pruning")
            raise StructuralResponseError("exhausted pruning validation")
        return _result(case)

    with pytest.raises(FatalIngestionRunError, match="threshold"):
        run_cases_concurrently(
            ["failure-1", "success", "failure-2", "failure-3", "pending"],
            run_case=run_case,
            max_workers=1,
            metrics={},
            fail_fast=False,
            is_fatal_exception=is_fatal_ingestion_exception,
        )

    assert attempted == ["failure-1", "success", "failure-2", "failure-3"]
    assert tracker.total_failures == 3


def test_authentication_failure_is_immediately_fatal():
    attempted = []

    def run_case(case, _index, _total, _worker_id):
        attempted.append(case)
        raise LLMAuthenticationError("invalid API key")

    with pytest.raises(FatalIngestionRunError, match="invalid API key"):
        run_cases_concurrently(
            ["first", "pending"],
            run_case=run_case,
            max_workers=1,
            metrics={},
            fail_fast=False,
            is_fatal_exception=is_fatal_ingestion_exception,
        )

    assert attempted == ["first"]


def test_fatal_permission_error_sets_shared_cancellation_event():
    cancel_event = threading.Event()
    other_worker_started = threading.Event()
    other_worker_observed_cancellation = threading.Event()

    def run_case(case, _index, _total, _worker_id):
        if case == "permission":
            assert other_worker_started.wait(timeout=2)
            raise PermissionError("forbidden")

        other_worker_started.set()
        if cancel_event.wait(timeout=2):
            other_worker_observed_cancellation.set()
            raise RuntimeError("cancelled cooperatively")
        return _result(case)

    with pytest.raises(FatalIngestionRunError, match="forbidden"):
        run_cases_concurrently(
            ["permission", "other"],
            run_case=run_case,
            max_workers=2,
            metrics={},
            fail_fast=False,
            is_fatal_exception=is_fatal_ingestion_exception,
            cancel_event=cancel_event,
        )

    assert cancel_event.is_set()
    assert other_worker_observed_cancellation.is_set()


def test_cooperative_cancellation_cannot_hide_root_fatal_error():
    tracker = StructuralFailureTracker(failure_limit=8)
    cancellation_finished = threading.Event()

    def run_case(case, _index, _total, _worker_id):
        if case == "root":
            fatal_error = FatalRunError(
                "Run structural failure threshold reached in pruning"
            )
            tracker.set_fatal(fatal_error)
            assert cancellation_finished.wait(timeout=2)
            raise fatal_error

        assert tracker.fatal_event.wait(timeout=2)
        cancellation_finished.set()
        raise CooperativeCancellationError(
            "Ingestion run cancellation was requested."
        )

    with pytest.raises(
        FatalIngestionRunError,
        match="threshold reached in pruning",
    ):
        run_cases_concurrently(
            ["root", "cancelled"],
            run_case=run_case,
            max_workers=2,
            metrics={},
            fail_fast=False,
            is_fatal_exception=is_fatal_ingestion_exception,
            cancellation_state=tracker,
        )


def test_structural_record_after_auth_fatal_preserves_auth_root():
    tracker = StructuralFailureTracker(failure_limit=8)
    both_started = threading.Barrier(2)
    structural_worker_finished = threading.Event()

    def run_case(case, _index, _total, _worker_id):
        both_started.wait(timeout=2)
        if case == "authentication":
            authentication_error = FatalRunError(
                "Authentication or quota failure"
            )
            tracker.set_fatal(authentication_error)
            assert structural_worker_finished.wait(timeout=2)
            raise authentication_error

        assert tracker.fatal_event.wait(timeout=2)
        try:
            tracker.record_structural_failure("pruning")
        finally:
            structural_worker_finished.set()

    with pytest.raises(FatalIngestionRunError) as raised:
        run_cases_concurrently(
            ["authentication", "structural"],
            run_case=run_case,
            max_workers=2,
            metrics={},
            fail_fast=False,
            is_fatal_exception=is_fatal_ingestion_exception,
            cancellation_state=tracker,
        )

    assert "Authentication or quota failure" in str(raised.value)
    assert "threshold already reached" not in str(raised.value)
    assert "0 failures" not in str(raised.value)


def test_real_stage_exhaustion_records_once_and_next_case_succeeds(tmp_path):
    tracker = StructuralFailureTracker(failure_limit=3)
    attempted = []

    class NoCache:
        def path_for(self, _prompt):
            return tmp_path / "response.json"

        def get(self, _prompt):
            return None

        def put(self, _prompt, **_kwargs):
            return tmp_path / "response.json"

        def update_text(self, _prompt, _text):
            return None

        def delete(self, _prompt):
            return None

    class ArtifactWriter:
        def save_failed_response(self, **_kwargs):
            return tmp_path / "failed.txt"

    def run_case(case, _index, _total, _worker_id):
        attempted.append(case)
        if case == "bad":
            stage_runner = IngestionStageRunner(
                llm=ScriptedLLMClient(['{"wrong": []}']),
                cache=NoCache(),
                artifact_writer=ArtifactWriter(),
                structural_failure_tracker=tracker,
                provider_attempts=1,
                validation_attempts=1,
                sleep_fn=lambda _seconds: None,
            )
            stage_runner.run(
                stage="mappings",
                prompt="bad response",
                expected_keys="mappings",
                validator=None,
            )
        return _result(case)

    outcome = run_cases_concurrently(
        ["bad", "good"],
        run_case=run_case,
        max_workers=1,
        metrics={},
        fail_fast=False,
        is_fatal_exception=is_fatal_ingestion_exception,
        cancel_event=tracker.fatal_event,
    )

    assert attempted == ["bad", "good"]
    assert tracker.total_failures == 1
    assert tracker.count("mappings") == 1
    assert outcome.summary.failed_cases == 1
    assert outcome.summary.succeeded_cases == 1
    assert outcome.summary.failed_case_ids == ("bad",)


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
