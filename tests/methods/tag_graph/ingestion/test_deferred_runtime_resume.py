"""TagGraph resume behavior layered on the generic deferred-retry scheduler.

Split out of tests/ingestion/test_deferred_runtime.py: this test exercises
FourPassCaseRunner's own partial-output reuse across a deferred retry, which
is owned by the TagGraph method implementation, not the neutral scheduler.
"""

from datetime import datetime

import pytest

from src.benchmarks.contracts import (
    BenchmarkCase,
    BenchmarkInteraction,
)
from src.ingestion.contracts import FailureDisposition
from src.ingestion.errors import DeferredRetryLimitError, is_fatal_ingestion_exception
from src.ingestion.retry import (
    CaseRetryConfig,
    is_transient_exception,
    run_case_with_retry,
)
from src.methods.tag_graph.ingestion.runtime import (
    FourPassIngestionConfig,
    FourPassCaseRunner,
)
from src.llm.errors import LLMConnectionError
from tests.evaluations.benchmarking.test_ingestion_runner import (
    FakePipeline,
    FakeStore,
)
from tests.ingestion_helpers import normalize_benchmark_case


def _default_classify_failure(error: Exception) -> FailureDisposition:
    """Same neutral fallback as tests/ingestion/test_deferred_runtime.py.

    This test's own fake pipeline only ever raises LLMConnectionError
    (transient), so TagGraph's real classifier is not needed here either --
    only FourPassCaseRunner's resume behavior is TagGraph-specific.
    """
    if is_fatal_ingestion_exception(error):
        return FailureDisposition.FATAL_RUN
    if isinstance(error, DeferredRetryLimitError):
        return FailureDisposition.TERMINAL_CASE
    if is_transient_exception(error):
        return FailureDisposition.DEFER_CASE
    return FailureDisposition.TERMINAL_CASE


def _runtime_api():
    from src.ingestion.deferred_runtime import (
        DeferredRetryConfig,
        run_cases_until_complete as run_neutral_cases_until_complete,
    )

    def run_cases_until_complete(*args, **kwargs):
        kwargs.setdefault("classify_failure", _default_classify_failure)
        return run_neutral_cases_until_complete(*args, **kwargs)

    return DeferredRetryConfig, run_cases_until_complete


def test_partial_case_output_is_reused_after_deferral(tmp_path):
    _config, run_cases_until_complete = _runtime_api()
    timestamp = datetime(2026, 7, 21, 10, 0)
    case = BenchmarkCase(
        benchmark="locomo",
        case_id="c1",
        display_name="C1",
        interactions=(
            BenchmarkInteraction(
                interaction_id="t1",
                source_id="s1",
                user_text="U1",
                assistant_text="A1",
                occurred_at=timestamp,
                note_date=timestamp.date(),
            ),
            BenchmarkInteraction(
                interaction_id="t2",
                source_id="s1",
                user_text="U2",
                assistant_text="A2",
                occurred_at=timestamp,
                note_date=timestamp.date(),
            ),
        ),
    )
    pipeline = FakePipeline()
    original_process_turn = pipeline.process_turn
    failed_once = False

    def process_turn(**kwargs):
        nonlocal failed_once
        if len(pipeline.calls) == 1 and not failed_once:
            failed_once = True
            raise LLMConnectionError("temporary connection failure")
        return original_process_turn(**kwargs)

    pipeline.process_turn = process_turn
    runner = FourPassCaseRunner(
        pipeline_factory=lambda **_kwargs: pipeline,
        store_factory=FakeStore,
        config=FourPassIngestionConfig(resume=True),
        log_fn=lambda _message: None,
    )

    def run_case(_case, _index, _total, _worker_id):
        return run_case_with_retry(
                lambda: runner.ingest_case(
                    normalize_benchmark_case(case), output_dir=tmp_path
                ),
            case_id=case.case_id,
            config=CaseRetryConfig(max_attempts=1),
            is_transient_fn=is_transient_exception,
            sleep_fn=lambda _seconds: None,
        )

    outcome = run_cases_until_complete(
        [case],
        run_case=run_case,
        max_workers=1,
        metrics={},
        sleep_fn=lambda _seconds: None,
    )

    result = outcome.successful_results[0]
    assert result.processed_count == 2
    assert result.skipped_count == 1


def test_case_failure_records_the_active_pipeline_stage(tmp_path):
    timestamp = datetime(2026, 7, 21, 10, 0)
    case = BenchmarkCase(
        benchmark="locomo",
        case_id="c1",
        display_name="C1",
        interactions=(
            BenchmarkInteraction(
                interaction_id="t1",
                source_id="s1",
                user_text="U1",
                assistant_text="A1",
                occurred_at=timestamp,
                note_date=timestamp.date(),
            ),
        ),
    )

    class FailingPipeline:
        def process_turn(self, **kwargs):
            kwargs["status_callback"]("mapping", "running")
            raise LLMConnectionError("temporary connection failure")

    runner = FourPassCaseRunner(
        pipeline_factory=lambda **_kwargs: FailingPipeline(),
        store_factory=FakeStore,
        config=FourPassIngestionConfig(resume=True),
        log_fn=lambda _message: None,
    )

    with pytest.raises(LLMConnectionError) as raised:
        runner.ingest_case(normalize_benchmark_case(case), output_dir=tmp_path)

    assert raised.value.retry_blocked_identity == "turn=t1;stage=mapping"


def test_longmemeval_case_marks_turns_with_export_evidence_scope(tmp_path):
    timestamp = datetime(2026, 7, 21, 10, 0)
    case = BenchmarkCase(
        benchmark="longmemeval",
        case_id="c1",
        display_name="C1",
        interactions=(
            BenchmarkInteraction(
                interaction_id="t1",
                source_id="s1",
                user_text="hi1 / 1",
                assistant_text="Hello!",
                occurred_at=timestamp,
                note_date=timestamp.date(),
            ),
        ),
    )
    pipeline = FakePipeline()
    runner = FourPassCaseRunner(
        pipeline_factory=lambda **_kwargs: pipeline,
        store_factory=FakeStore,
        config=FourPassIngestionConfig(resume=True),
        log_fn=lambda _message: None,
    )

    runner.ingest_case(
        normalize_benchmark_case(case),
        output_dir=tmp_path,
    )

    assert (
        pipeline.calls[0]["turn"].evidence_source_format
        == "longmemeval_export_v1"
    )
