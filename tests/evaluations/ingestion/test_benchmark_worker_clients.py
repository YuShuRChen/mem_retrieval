from pathlib import Path

import pytest

from src.evaluations.benchmarking.runtime_contracts import CaseRunSummary
from src.evaluations.ingestion.concurrent_runtime import ConcurrentRunOutcome
from src.methods.tag_graph.ingestion.circuit_breaker import FatalRunError


class ClientRequested(RuntimeError):
    pass


@pytest.mark.parametrize(
    ("module_name", "function_name", "extra_options"),
    [
        (
            "src.evaluations.longmemeval_runtime",
            "run_longmemeval_ingestion",
            {},
        ),
        (
            "src.evaluations.atant_runtime",
            "run_atant_four_pass_ingestion",
            {},
        ),
        (
            "src.evaluations.locomo_runtime",
            "run_locomo_ingestion",
            {"rendering_mode": "speaker_caption"},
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
            {},
        ),
        (
            "src.evaluations.atant_runtime",
            "run_atant_four_pass_ingestion",
            {},
        ),
        (
            "src.evaluations.locomo_runtime",
            "run_locomo_ingestion",
            {"rendering_mode": "speaker_caption"},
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
