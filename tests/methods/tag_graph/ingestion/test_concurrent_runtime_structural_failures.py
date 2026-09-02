"""TagGraph structural-failure behavior layered on the generic concurrent runtime.

Split out of tests/ingestion/test_concurrent_runtime.py: these tests exercise
TagGraph-specific failure types (StructuralResponseError, FatalRunError,
IngestionStageRunner) rather than the neutral scheduler alone, so they belong
under the TagGraph method's own test tree.
"""

from dataclasses import dataclass
import threading
from pathlib import Path

import pytest

from src.ingestion.concurrent_runtime import run_cases_concurrently
from src.ingestion.contracts import IngestionCaseResult
from src.ingestion.errors import FatalIngestionRunError
from src.ingestion.errors import is_fatal_ingestion_exception
from src.methods.tag_graph.ingestion.circuit_breaker import (
    CooperativeCancellationError,
    FatalRunError,
    StructuralFailureTracker,
)
from src.methods.tag_graph.ingestion.errors import StructuralResponseError
from src.methods.tag_graph.ingestion.stage_runner import IngestionStageRunner
from tests.methods.tag_graph.ingestion.test_helpers import ScriptedLLMClient


def _is_fatal(error):
    return is_fatal_ingestion_exception(error) or isinstance(
        error, FatalRunError
    )


@dataclass(frozen=True)
class _Case:
    case_id: str


def _result(case_id: str, *, processed: int = 1) -> IngestionCaseResult:
    return IngestionCaseResult(
        source="test",
        case_id=case_id,
        output_dir=Path(case_id),
        processed_count=processed,
        skipped_count=1,
    )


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
        is_fatal_exception=_is_fatal,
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
            is_fatal_exception=_is_fatal,
            cancellation_state=tracker,
        )

    assert attempted == ["failure-1", "success", "failure-2", "failure-3"]
    assert tracker.total_failures == 3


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
            is_fatal_exception=_is_fatal,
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
            is_fatal_exception=_is_fatal,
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
        is_fatal_exception=_is_fatal,
        cancel_event=tracker.fatal_event,
    )

    assert attempted == ["bad", "good"]
    assert tracker.total_failures == 1
    assert tracker.count("mappings") == 1
    assert outcome.summary.failed_cases == 1
    assert outcome.summary.succeeded_cases == 1
    assert outcome.summary.failed_case_ids == ("bad",)
