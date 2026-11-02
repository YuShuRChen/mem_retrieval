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
from src.ingestion.errors import CaseNeedsInterventionError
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


@pytest.mark.parametrize("exhausted", [False, True])
def test_runtime_identifies_cached_failure_and_terminal_recovery_budget(tmp_path, exhausted):
    from datetime import date
    from src.ingestion.contracts import IngestionCaseInput, IngestionTurnInput, IngestionMessage
    from src.methods.tag_graph.ingestion.extraction_contracts import ExtractionFailure

    failure = ExtractionFailure(
        stage="pass_1_user_concepts", reason="received_unusable_output", attempts=3,
        cached=True, recovery_exhausted=exhausted, fresh_recovery_rounds=2,
    )
    class Pipeline:
        def process_turn(self, **kwargs):
            raise failure
    runner = FourPassCaseRunner(
        pipeline_factory=lambda **kwargs: Pipeline(), store_factory=FakeStore,
    )
    case = IngestionCaseInput(
        source="test", case_id="case-1", artifact_name="case-1", turns=(
            IngestionTurnInput(turn_id="t1", source_id="s1", occurred_on=date(2026, 1, 1),
                               ordinal=1, messages=(IngestionMessage("user", "hello"),)),
        ),
    )
    expected = CaseNeedsInterventionError if exhausted else ExtractionFailure
    with pytest.raises(expected) as raised:
        runner.ingest_case(case, output_dir=tmp_path)
    if exhausted:
        assert raised.value.last_error is failure
        assert raised.value.no_progress_attempts == 3
    else:
        assert raised.value.retry_failure_kind == "cached_output"
        assert raised.value.retry_blocked_identity == "turn=t1;stage=pass_1_user_concepts"


def test_fresh_stage_recovery_reuses_successful_prefix(tmp_path):
    from datetime import date
    from src.ingestion.contracts import IngestionCaseInput, IngestionTurnInput, IngestionMessage
    from src.ingestion.deferred_runtime import DeferredRetryConfig, run_cases_until_complete
    from src.methods.tag_graph.ingestion.failure_policy import classify_case_failure
    from tests.methods.tag_graph.ingestion.test_extraction_runtime import _runner, _run, _response, _candidate

    clock = [1000.0]
    extraction, client = _runner(tmp_path, ["not json", _response(_candidate("likes apples", "I like apples"))], attempts=1)
    extraction.retry_extraction_failures = True
    extraction.clock_fn = lambda: clock[0]
    pipeline = FakePipeline()
    original = pipeline.process_turn
    prefix_snapshots = []
    def process_turn(**kwargs):
        if kwargs["turn"].user_text == "U2":
            note = next(tmp_path.glob("2026-01-01-001-*.md"))
            prefix_snapshots.append(note.read_bytes())
            _run(extraction)
        return original(**kwargs)
    pipeline.process_turn = process_turn
    runner = FourPassCaseRunner(pipeline_factory=lambda **kwargs: pipeline, store_factory=FakeStore)
    case = IngestionCaseInput(source="test", case_id="case-1", artifact_name="case-1", turns=tuple(
        IngestionTurnInput(turn_id=f"t{i}", source_id="s1", occurred_on=date(2026, 1, 1), ordinal=i,
                           messages=(IngestionMessage("user", f"U{i}"),)) for i in (1, 2)
    ))
    def sleep(seconds):
        import math
        clock[0] += math.ceil(seconds)
    outcome = run_cases_until_complete(
        [case], run_case=lambda *_: runner.ingest_case(case, output_dir=tmp_path),
        max_workers=1, metrics={},
        retry_config=DeferredRetryConfig(initial_wait_seconds=120, max_wait_seconds=120, max_attempts=None),
        sleep_fn=sleep,
        classify_failure=lambda error: classify_case_failure(error, retry_extraction_failures=True),
    )
    assert outcome.summary.succeeded_cases == 1
    assert client.call_count == 2
    assert len(pipeline.calls) == 2
    assert len(prefix_snapshots) == 2 and prefix_snapshots[0] == prefix_snapshots[1]
    assert outcome.successful_results[0].skipped_count == 1


def test_exhausted_extraction_rounds_persist_requires_intervention(tmp_path):
    import json
    from datetime import date
    from src.ingestion.contracts import IngestionCaseInput, IngestionTurnInput, IngestionMessage
    from src.ingestion.deferred_runtime import DeferredRetryConfig, run_cases_until_complete
    from src.methods.tag_graph.ingestion.failure_policy import classify_case_failure
    from tests.methods.tag_graph.ingestion.test_extraction_runtime import _runner, _run
    clock = [1000.0]
    extraction, client = _runner(tmp_path, ["not json"] * 3, attempts=1)
    extraction.retry_extraction_failures = True
    extraction.clock_fn = lambda: clock[0]
    class Pipeline:
        def process_turn(self, **kwargs):
            _run(extraction)
    runner = FourPassCaseRunner(pipeline_factory=lambda **kwargs: Pipeline(), store_factory=FakeStore)
    case = IngestionCaseInput(source="test", case_id="case-1", artifact_name="case-1", turns=(
        IngestionTurnInput(turn_id="t1", source_id="s1", occurred_on=date(2026, 1, 1), ordinal=1,
                           messages=(IngestionMessage("user", "test"),)),
    ))
    def sleep(seconds):
        import math
        clock[0] += math.ceil(seconds)
    retry_path = tmp_path / "retry-state.json"
    outcome = run_cases_until_complete(
        [case], run_case=lambda *_: runner.ingest_case(case, output_dir=tmp_path),
        max_workers=1, metrics={}, retry_state_path=retry_path,
        retry_config=DeferredRetryConfig(initial_wait_seconds=120, max_wait_seconds=120, max_attempts=None),
        sleep_fn=sleep,
        classify_failure=lambda error: classify_case_failure(error, retry_extraction_failures=True),
    )
    assert client.call_count == 3
    assert isinstance(outcome.case_failures[0].error, CaseNeedsInterventionError)
    assert outcome.summary.metrics["needs_intervention_failures"] == 1
    assert outcome.summary.metrics["fresh_model_output_failures"] == 3
    record = json.loads(retry_path.read_text())["cases"]["case-1"]
    assert record["requires_intervention"]
    assert record["fresh_model_output_failures"] == 3
    assert record["cached_failure_replays"] == 0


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
