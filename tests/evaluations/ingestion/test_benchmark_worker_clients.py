from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.evaluations.benchmarking.runtime_contracts import CaseRunSummary
from src.evaluations.ingestion.concurrent_runtime import ConcurrentRunOutcome
from src.evaluations.ingestion.deferred_runtime import DeferredRetryConfig
from src.methods.tag_graph.ingestion.circuit_breaker import FatalRunError
from src.llm.errors import LLMConnectionError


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


@pytest.mark.parametrize(
    ("module_name", "function_name", "extra_options"),
    [
        (
            "src.evaluations.longmemeval_runtime",
            "run_longmemeval_ingestion",
            {"model": "gpt-4o", "model_context_limit": 65536, "model_output_limit": 32768},
        ),
        (
            "src.evaluations.atant_runtime",
            "run_atant_four_pass_ingestion",
            {"model": "gpt-4o", "model_context_limit": 65536, "model_output_limit": 32768},
        ),
        (
            "src.evaluations.locomo_runtime",
            "run_locomo_ingestion",
            {"model": "gpt-4o", "rendering_mode": "speaker_caption", "model_context_limit": 65536, "model_output_limit": 32768},
        ),
    ],
)
def test_four_pass_runtime_requests_client_after_worker_id_is_known(
    monkeypatch,
    module_name,
    function_name,
    extra_options,
):
    module = __import__(module_name, fromlist=[function_name])
    run_ingestion = getattr(module, function_name)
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

    monkeypatch.setattr(module, "run_cases_concurrently", fake_run_cases)

    run_ingestion(
        cases_to_run=[object()],
        base_out_dir=Path("/unused"),
        create_llm_for_worker=create_llm_for_worker,
        provider="mock",
        workers=5,
        **extra_options,
    )

    assert observed_max_workers == [5]
    assert requested_worker_ids == [4]


@pytest.mark.parametrize(
    ("module_name", "function_name", "extra_options"),
    [
        (
            "src.evaluations.longmemeval_runtime",
            "run_longmemeval_ingestion",
            {"model": "gpt-4o", "model_context_limit": 65536, "model_output_limit": 32768},
        ),
        (
            "src.evaluations.atant_runtime",
            "run_atant_four_pass_ingestion",
            {"model": "gpt-4o", "model_context_limit": 65536, "model_output_limit": 32768},
        ),
        (
            "src.evaluations.locomo_runtime",
            "run_locomo_ingestion",
            {"model": "gpt-4o", "rendering_mode": "speaker_caption", "model_context_limit": 65536, "model_output_limit": 32768},
        ),
    ],
)
@pytest.mark.parametrize(
    ("retry_until_complete", "expected_abort_on_threshold"),
    [(False, True), (True, False)],
)
def test_four_pass_retry_mode_configures_structural_tracker(
    monkeypatch,
    module_name,
    function_name,
    extra_options,
    retry_until_complete,
    expected_abort_on_threshold,
):
    module = __import__(module_name, fromlist=[function_name])
    run_ingestion = getattr(module, function_name)
    real_tracker_type = module.StructuralFailureTracker
    created_trackers = []

    def create_tracker(*args, **kwargs):
        tracker = real_tracker_type(*args, **kwargs)
        created_trackers.append(tracker)
        return tracker

    def fake_run_cases(cases, *, metrics, **_kwargs):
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

    monkeypatch.setattr(module, "StructuralFailureTracker", create_tracker)
    monkeypatch.setattr(module, "run_cases_concurrently", fake_run_cases)

    run_ingestion(
        cases_to_run=[],
        base_out_dir=Path("/unused"),
        create_llm_for_worker=lambda _worker_id: object(),
        provider="mock",
        workers=1,
        retry_failed_cases_until_complete=retry_until_complete,
        **extra_options,
    )

    assert len(created_trackers) == 1
    tracker = created_trackers[0]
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


@pytest.mark.parametrize(
    ("module_name", "function_name", "extra_options"),
    [
        (
            "src.evaluations.longmemeval_runtime",
            "run_longmemeval_ingestion",
            {"model": "gpt-4o", "model_context_limit": 65536, "model_output_limit": 32768},
        ),
        (
            "src.evaluations.atant_runtime",
            "run_atant_four_pass_ingestion",
            {"model": "gpt-4o", "model_context_limit": 65536, "model_output_limit": 32768},
        ),
        (
            "src.evaluations.locomo_runtime",
            "run_locomo_ingestion",
            {"model": "gpt-4o", "rendering_mode": "speaker_caption", "model_context_limit": 65536, "model_output_limit": 32768},
        ),
    ],
)
@pytest.mark.parametrize("retry_until_complete", [False, True])
def test_four_pass_runtime_selects_expected_execution_engine(
    monkeypatch,
    module_name,
    function_name,
    extra_options,
    retry_until_complete,
):
    module = __import__(module_name, fromlist=[function_name])
    run_ingestion = getattr(module, function_name)
    one_round = MagicMock(
        side_effect=lambda *_args, **kwargs: _empty_outcome(
            kwargs["metrics"]
        )
    )
    deferred = MagicMock(
        side_effect=lambda *_args, **kwargs: _empty_outcome(
            kwargs["metrics"]
        )
    )
    monkeypatch.setattr(module, "run_cases_concurrently", one_round)
    monkeypatch.setattr(module, "run_cases_until_complete", deferred)

    run_ingestion(
        cases_to_run=[],
        base_out_dir=Path("/unused"),
        create_llm_for_worker=lambda _worker_id: object(),
        provider="mock",
        workers=3,
        retry_failed_cases_until_complete=retry_until_complete,
        deferred_retry_config=DeferredRetryConfig(
            initial_wait_seconds=3,
            backoff_multiplier=1.5,
            max_wait_seconds=9,
        ),
        **extra_options,
    )

    selected = deferred if retry_until_complete else one_round
    unselected = one_round if retry_until_complete else deferred
    selected.assert_called_once()
    unselected.assert_not_called()
    assert selected.call_args.args == ([],)
    options = selected.call_args.kwargs
    assert callable(options["run_case"])
    assert options["max_workers"] == 3
    assert options["fail_fast"] is False
    assert callable(options["is_fatal_exception"])
    assert options["cancellation_state"].fatal_event is (
        options["cancel_event"]
    )
    if retry_until_complete:
        assert options["retry_config"] == DeferredRetryConfig(
            initial_wait_seconds=3,
            backoff_multiplier=1.5,
            max_wait_seconds=9,
        )
    else:
        assert "retry_config" not in options


@pytest.mark.parametrize(
    ("module_name", "function_name", "extra_options"),
    [
        (
            "src.evaluations.longmemeval_runtime",
            "run_longmemeval_ingestion",
            {"model": "gpt-4o", "model_context_limit": 65536, "model_output_limit": 32768},
        ),
        (
            "src.evaluations.atant_runtime",
            "run_atant_four_pass_ingestion",
            {"model": "gpt-4o", "model_context_limit": 65536, "model_output_limit": 32768},
        ),
        (
            "src.evaluations.locomo_runtime",
            "run_locomo_ingestion",
            {"model": "gpt-4o", "rendering_mode": "speaker_caption", "model_context_limit": 65536, "model_output_limit": 32768},
        ),
    ],
)
def test_four_pass_runtime_preserves_deferred_scheduler_metrics(
    monkeypatch,
    module_name,
    function_name,
    extra_options,
):
    module = __import__(module_name, fromlist=[function_name])
    run_ingestion = getattr(module, function_name)
    scheduler_metrics = {
        "deferred_rounds_completed": 2,
        "deferred_case_attempts": 7,
    }
    deferred = MagicMock(
        return_value=_empty_outcome(scheduler_metrics)
    )
    monkeypatch.setattr(module, "run_cases_until_complete", deferred)

    summary = run_ingestion(
        cases_to_run=[],
        base_out_dir=Path("/unused"),
        create_llm_for_worker=lambda _worker_id: object(),
        provider="mock",
        workers=1,
        retry_failed_cases_until_complete=True,
        **extra_options,
    )

    assert summary.metrics["deferred_rounds_completed"] == 2
    assert summary.metrics["deferred_case_attempts"] == 7
    assert summary.metrics["structural_failures_total"] == 0
    assert summary.metrics["structural_failures_by_stage"] == {
        "concepts": 0,
        "mappings": 0,
        "pruning": 0,
    }


@pytest.mark.parametrize(
    ("module_name", "function_name", "case", "extra_options"),
    [
        (
            "src.evaluations.longmemeval_runtime",
            "run_longmemeval_ingestion",
            SimpleNamespace(case_id="case-1", metadata={}),
            {"model": "gpt-4o", "model_context_limit": 65536, "model_output_limit": 32768},
        ),
        (
            "src.evaluations.atant_runtime",
            "run_atant_four_pass_ingestion",
            SimpleNamespace(
                case_id="1",
                metadata={"story_name": "Story"},
            ),
            {"model": "gpt-4o", "model_context_limit": 65536, "model_output_limit": 32768},
        ),
        (
            "src.evaluations.locomo_runtime",
            "run_locomo_ingestion",
            SimpleNamespace(
                case_id="case-1",
                metadata={"source_index": 0},
            ),
            {"model": "gpt-4o", "rendering_mode": "speaker_caption", "model_context_limit": 65536, "model_output_limit": 32768},
        ),
    ],
)
def test_deferred_failures_are_logged_without_terminal_error(
    monkeypatch,
    tmp_path,
    module_name,
    function_name,
    case,
    extra_options,
):
    module = __import__(module_name, fromlist=[function_name])
    run_ingestion = getattr(module, function_name)
    output = MagicMock()

    def fake_deferred_run(cases, **kwargs):
        kwargs["on_case_failure"](
            cases[0],
            LLMConnectionError("temporary provider failure"),
            1,
            True,
        )
        return _empty_outcome(kwargs["metrics"])

    monkeypatch.setattr(
        module,
        "run_cases_until_complete",
        fake_deferred_run,
    )

    run_ingestion(
        cases_to_run=[case],
        base_out_dir=tmp_path,
        create_llm_for_worker=lambda _worker_id: object(),
        provider="mock",
        workers=1,
        retry_failed_cases_until_complete=True,
        output=output,
        **extra_options,
    )

    output.case_failed.assert_not_called()
    logs = list(tmp_path.rglob("ingestion.log"))
    assert len(logs) == 1
    log_text = logs[0].read_text(encoding="utf-8")
    assert "[CASE DEFERRED]" in log_text
    assert "error_type=LLMConnectionError" in log_text
    assert "temporary provider failure" in log_text
