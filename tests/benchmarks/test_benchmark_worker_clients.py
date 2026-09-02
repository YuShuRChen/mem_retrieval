"""Tests for worker client creation and execution engine dispatch in generic ingestion runtime."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.benchmarks.bootstrap import get_builtin_adapter
from src.benchmarks.contracts import BenchmarkCase
from src.benchmarks.ingestion_builtins import (
    build_builtin_ingestion_profile_registry,
)
from src.ingestion.results import CaseRunSummary
from src.ingestion.contracts import CacheMode, IngestionRunConfig
from src.ingestion.concurrent_runtime import ConcurrentRunOutcome
from src.ingestion.deferred_runtime import DeferredRetryConfig
from src.ingestion.output import NullIngestionOutput
from src.ingestion.runtime import run_ingestion
from src.llm.errors import LLMConnectionError
from src.methods.tag_graph.ingestion.circuit_breaker import (
    FatalRunError,
    StructuralFailureTracker,
)
from src.methods.tag_graph.ingestion.method import FourPassIngestionMethod
from src.methods.tag_graph.ingestion.settings import FourPassIngestionSettings


class ClientRequested(RuntimeError):
    pass


def _empty_outcome(metrics):
    return ConcurrentRunOutcome(
        summary=CaseRunSummary(
            total_cases=0,
            succeeded_cases=0,
            failed_cases=0,
            skipped_interactions=0,
            processed_interactions=0,
            metrics=metrics,
        ),
        successful_results=(),
    )


def _invoke_runtime(benchmark: str, **kwargs):
    adapter = get_builtin_adapter(benchmark)
    profile = build_builtin_ingestion_profile_registry().get(benchmark)

    cases = kwargs.pop("cases_to_run", ())
    if not isinstance(cases, tuple):
        cases = tuple(cases)

    workers = kwargs.pop("workers", 1)
    rendering_mode = kwargs.pop("rendering_mode", None)
    resolved_rendering_mode = profile.resolve_rendering_mode(rendering_mode)
    normalized_cases = profile.to_ingestion_inputs(
        cases,
        rendering_mode=rendering_mode,
        artifact_name_for=adapter.output_case_name,
    )
    source_identity = {
        "rendering_mode": resolved_rendering_mode,
        "input_modality": profile.input_modality_resolver(resolved_rendering_mode),
        "note_identity_version": profile.source_normalization_version,
    }
    settings = FourPassIngestionSettings(
        provider=kwargs.pop("provider", "mock"),
        model=kwargs.pop("model", "gpt-4o"),
        cache_mode=kwargs.pop("cache_mode", CacheMode.DISABLED),
        provider_attempts=kwargs.pop("provider_attempts", 3),
        validation_attempts=kwargs.pop("validation_attempts", 3),
        model_context_limit=kwargs.pop("model_context_limit", 65536),
        model_output_limit=kwargs.pop("model_output_limit", 32768),
        source_identity=source_identity,
    )
    method = FourPassIngestionMethod(settings=settings)
    context = IngestionRunConfig(
        source=benchmark,
        cases=normalized_cases,
        output_root=kwargs.pop("base_out_dir", Path("/unused")),
        workers_per_slot=workers,
        total_workers=workers,
        authentication_slot_count=1,
        case_attempts=kwargs.pop("case_attempts", 3),
        create_worker_client=kwargs.pop("create_llm_for_worker", lambda _: MagicMock()),
        output=kwargs.pop("output", NullIngestionOutput()),
        retry_failed_cases_until_complete=kwargs.pop("retry_failed_cases_until_complete", False),
        deferred_retry_config=kwargs.pop("deferred_retry_config", DeferredRetryConfig()),
    )
    return run_ingestion(context, method=method)


@pytest.mark.parametrize("benchmark", ["longmemeval", "atant", "locomo"])
def test_four_pass_runtime_requests_client_after_worker_id_is_known(
    monkeypatch,
    benchmark,
):
    requested_worker_ids = []
    observed_max_workers = []

    def create_llm_for_worker(worker_id):
        requested_worker_ids.append(worker_id)
        raise ClientRequested

    def fake_run_cases(
        cases,
        *,
        run_case,
        max_workers,
        metrics,
        **_kwargs,
    ):
        observed_max_workers.append(max_workers)
        with pytest.raises(ClientRequested):
            run_case(cases[0], 1, len(cases), 4)
        return ConcurrentRunOutcome(
            summary=CaseRunSummary(
                total_cases=len(cases),
                succeeded_cases=0,
                failed_cases=0,
                skipped_interactions=0,
                processed_interactions=0,
                metrics=metrics,
            ),
            successful_results=(),
        )

    monkeypatch.setattr("src.ingestion.runtime.run_cases_concurrently", fake_run_cases)

    case = BenchmarkCase(benchmark=benchmark, case_id="c1", display_name="c1", interactions=())
    rendering_mode = "speaker_caption" if benchmark == "locomo" else "default"
    _invoke_runtime(
        benchmark,
        cases_to_run=[case],
        create_llm_for_worker=create_llm_for_worker,
        workers=5,
        rendering_mode=rendering_mode,
    )

    assert observed_max_workers == [5]
    assert requested_worker_ids == [4]


@pytest.mark.parametrize(
    ("retry_until_complete", "expected_abort_on_threshold"),
    [(False, True), (True, False)],
)
def test_four_pass_retry_mode_configures_structural_tracker(
    retry_until_complete,
    expected_abort_on_threshold,
):
    tracker = StructuralFailureTracker(
        failure_limit=8,
        abort_on_threshold=not retry_until_complete,
    )
    assert tracker.abort_on_threshold is expected_abort_on_threshold

    if expected_abort_on_threshold:
        for _ in range(7):
            tracker.record_structural_failure("concepts")
        with pytest.raises(FatalRunError):
            tracker.record_structural_failure("concepts")
    else:
        for _ in range(9):
            tracker.record_structural_failure("concepts")
        assert tracker.total_failures == 9
        assert not tracker.fatal_event.is_set()


@pytest.mark.parametrize("benchmark", ["longmemeval", "atant", "locomo"])
@pytest.mark.parametrize("retry_until_complete", [False, True])
def test_four_pass_runtime_selects_expected_execution_engine(
    monkeypatch,
    benchmark,
    retry_until_complete,
):
    one_round = MagicMock(
        side_effect=lambda *_args, **kwargs: _empty_outcome(kwargs["metrics"])
    )
    deferred = MagicMock(
        side_effect=lambda *_args, **kwargs: _empty_outcome(kwargs["metrics"])
    )
    monkeypatch.setattr("src.ingestion.runtime.run_cases_concurrently", one_round)
    monkeypatch.setattr("src.ingestion.runtime.run_cases_until_complete", deferred)

    case = BenchmarkCase(benchmark=benchmark, case_id="c1", display_name="c1", interactions=())
    rendering_mode = "speaker_caption" if benchmark == "locomo" else "default"
    _invoke_runtime(
        benchmark,
        cases_to_run=[case],
        create_llm_for_worker=lambda _worker_id: object(),
        workers=3,
        retry_failed_cases_until_complete=retry_until_complete,
        deferred_retry_config=DeferredRetryConfig(
            initial_wait_seconds=3,
            backoff_multiplier=1.5,
            max_wait_seconds=9,
        ),
        rendering_mode=rendering_mode,
    )

    selected = deferred if retry_until_complete else one_round
    unselected = one_round if retry_until_complete else deferred
    selected.assert_called_once()
    unselected.assert_not_called()
    selected_case = selected.call_args.args[0][0]
    assert selected_case.case_id == case.case_id
    assert selected_case.source == benchmark
    options = selected.call_args.kwargs
    assert callable(options["run_case"])
    assert options["max_workers"] == 3
    assert options["fail_fast"] is False
    assert callable(options["is_fatal_exception"])
    assert options["cancel_event"] is not None
    if retry_until_complete:
        assert options["retry_config"] == DeferredRetryConfig(
            initial_wait_seconds=3,
            backoff_multiplier=1.5,
            max_wait_seconds=9,
        )
    else:
        assert "retry_config" not in options


@pytest.mark.parametrize("benchmark", ["longmemeval", "atant", "locomo"])
def test_four_pass_runtime_preserves_deferred_scheduler_metrics(
    monkeypatch,
    benchmark,
):
    scheduler_metrics = {
        "deferred_rounds_completed": 2,
        "deferred_case_attempts": 7,
    }
    deferred = MagicMock(return_value=_empty_outcome(scheduler_metrics))
    monkeypatch.setattr("src.ingestion.runtime.run_cases_until_complete", deferred)

    case = BenchmarkCase(benchmark=benchmark, case_id="c1", display_name="c1", interactions=())
    rendering_mode = "speaker_caption" if benchmark == "locomo" else "default"
    summary = _invoke_runtime(
        benchmark,
        cases_to_run=[case],
        create_llm_for_worker=lambda _worker_id: object(),
        workers=1,
        retry_failed_cases_until_complete=True,
        rendering_mode=rendering_mode,
    )

    assert summary.metrics["deferred_rounds_completed"] == 2
    assert summary.metrics["deferred_case_attempts"] == 7


@pytest.mark.parametrize("benchmark", ["longmemeval", "atant", "locomo"])
def test_deferred_failures_are_logged_without_terminal_error(
    monkeypatch,
    tmp_path,
    benchmark,
):
    output = MagicMock()

    def fake_deferred_run(cases, **kwargs):
        kwargs["on_case_failure"](
            cases[0],
            LLMConnectionError("temporary provider failure"),
            1,
            True,
        )
        return _empty_outcome(kwargs["metrics"])

    monkeypatch.setattr("src.ingestion.runtime.run_cases_until_complete", fake_deferred_run)

    adapter = get_builtin_adapter(benchmark)
    case = BenchmarkCase(
        benchmark=benchmark,
        case_id="case-1",
        display_name="Case 1",
        interactions=(),
        metadata={"story_name": "Story", "source_index": 0},
    )
    case_dir = tmp_path / adapter.output_case_name(case)
    case_dir.mkdir(parents=True, exist_ok=True)

    rendering_mode = "speaker_caption" if benchmark == "locomo" else "default"
    _invoke_runtime(
        benchmark,
        cases_to_run=[case],
        base_out_dir=tmp_path,
        create_llm_for_worker=lambda _worker_id: object(),
        workers=1,
        retry_failed_cases_until_complete=True,
        output=output,
        rendering_mode=rendering_mode,
    )

    output.case_failed.assert_not_called()
    logs = list(tmp_path.rglob("ingestion.log"))
    assert len(logs) == 1
    log_text = logs[0].read_text(encoding="utf-8")
    assert "[CASE DEFERRED]" in log_text
    assert "error_type=LLMConnectionError" in log_text
    assert "temporary provider failure" in log_text
