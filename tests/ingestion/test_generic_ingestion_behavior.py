"""Behavior tests for the method-independent ingestion runtime."""

from __future__ import annotations

import threading
from datetime import date, datetime
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.benchmarks.contracts import BenchmarkCase, BenchmarkInteraction
from src.benchmarks.ingestion_profiles import (
    ATANT_PROFILE,
    LOCOMO_PROFILE,
    LONGMEMEVAL_PROFILE,
)
from src.ingestion.contracts import (
    CacheMode,
    FailureDisposition,
    IngestionCaseInput,
    IngestionCaseResult,
    IngestionMessage,
    IngestionPreflightResult,
    IngestionRunConfig,
    IngestionTurnInput,
)
from src.ingestion.deferred_runtime import DeferredRetryConfig
from src.ingestion.errors import DeferredRetryLimitError
from src.ingestion.output import NullIngestionOutput
from src.ingestion.results import CaseRunSummary
from src.ingestion.runtime import run_ingestion
from src.ingestion.work_plan import IngestionWorkPlan


class _CancellationState:
    def __init__(self):
        self.fatal_event = threading.Event()
        self.root_fatal_error = None

    def set_fatal(self, error):
        if self.root_fatal_error is None:
            self.root_fatal_error = error
        self.fatal_event.set()
        return self.root_fatal_error


class FakeMethodRun:
    def __init__(self, *, fail: bool = False):
        self.cancellation_state = _CancellationState()
        self.fail = fail
        self.seen_cases = []
        self.preflight_cases = ()
        self.accumulated = []

    def preflight(self, cases):
        self.preflight_cases = tuple(cases)
        return IngestionPreflightResult(
            work_plan=IngestionWorkPlan.from_cases(cases),
            method_identity={"fake": True},
        )

    def ingest_case(self, case, context):
        self.seen_cases.append(case)
        if self.fail:
            raise RuntimeError("deterministic fake-method failure")
        note = context.case_dir / "fake-note.txt"
        note.write_text("fake method output\n", encoding="utf-8")
        return IngestionCaseResult(
            source=case.source,
            case_id=case.case_id,
            output_dir=context.case_dir,
            processed_count=len(case.turns),
            metrics={"stored_items": len(case.turns)},
            display_metrics={"stored_items": len(case.turns)},
        )

    def classify_failure(self, _error):
        return FailureDisposition.TERMINAL_CASE

    def is_fatal_failure(self, _error):
        return False

    def accumulate_case_result(self, result):
        self.accumulated.append(result)

    def final_metrics(self):
        return {"fake_cases": len(self.accumulated)}

class FakeMethod:
    name = "fake"

    def __init__(self, *, fail: bool = False):
        self.run = FakeMethodRun(fail=fail)
        self.config = None

    def start_run(self, config):
        self.config = config
        return self.run


def _benchmark_case(source: str, case_id: str = "case-1") -> BenchmarkCase:
    return BenchmarkCase(
        benchmark=source,
        case_id=case_id,
        display_name=case_id,
        interactions=(
            BenchmarkInteraction(
                interaction_id="turn-1",
                source_id="source-1",
                session_id="session-1",
                user_text="Hello",
                assistant_text="World",
                occurred_at=datetime(2026, 1, 1, 12, 0),
                note_date=date(2026, 1, 1),
                note_ordinal=1,
            ),
        ),
    )


def _config(
    tmp_path: Path,
    *,
    profile,
    cases,
    workers: int = 1,
    output=None,
    create_llm_for_worker=None,
    mark_case_dirty=None,
) -> IngestionRunConfig:
    mode = profile.default_rendering_mode
    normalized = profile.to_ingestion_inputs(
        cases,
        rendering_mode=mode,
        artifact_name_for=lambda case: f"artifact-{case.case_id}",
    )
    return IngestionRunConfig(
        source=profile.benchmark,
        cases=normalized,
        output_root=tmp_path,
        workers_per_slot=workers,
        total_workers=workers,
        authentication_slot_count=1,
        case_attempts=1,
        create_worker_client=(
            create_llm_for_worker or (lambda _worker_id: object())
        ),
        output=output or NullIngestionOutput(),
        retry_failed_cases_until_complete=False,
        deferred_retry_config=DeferredRetryConfig(),
        mark_case_dirty=mark_case_dirty,
    )


@pytest.mark.parametrize(
    "profile",
    (ATANT_PROFILE, LOCOMO_PROFILE, LONGMEMEVAL_PROFILE),
)
def test_generic_runtime_processes_each_benchmark_with_fake_method(
    tmp_path, profile
):
    method = FakeMethod()
    config = _config(
        tmp_path,
        profile=profile,
        cases=(_benchmark_case(profile.benchmark),),
    )

    summary = run_ingestion(config, method=method)

    assert isinstance(summary, CaseRunSummary)
    assert summary.is_complete
    assert summary.metrics["fake_cases"] == 1
    assert (tmp_path / "artifact-case-1" / "fake-note.txt").is_file()
    assert method.run.preflight_cases == config.cases
    assert method.run.seen_cases == list(config.cases)


def test_fake_method_does_not_receive_benchmark_contracts(tmp_path):
    method = FakeMethod()
    config = _config(
        tmp_path,
        profile=ATANT_PROFILE,
        cases=(_benchmark_case("atant"),),
    )

    run_ingestion(config, method=method)

    seen = method.run.seen_cases[0]
    assert type(seen).__module__ == "src.ingestion.contracts"
    assert seen.turns[0].occurred_on == date(2026, 1, 1)


def test_terminal_method_failure_is_reported_once(tmp_path):
    output = MagicMock()
    method = FakeMethod(fail=True)
    config = _config(
        tmp_path,
        profile=ATANT_PROFILE,
        cases=(_benchmark_case("atant"),),
        output=output,
    )

    summary = run_ingestion(config, method=method)

    assert summary.failed_cases == 1
    output.case_failed.assert_called_once()
    output.case_settled.assert_called_once_with(
        case_id="case-1", succeeded=False
    )


@pytest.mark.parametrize("fail", (False, True))
def test_runtime_marks_case_active_until_it_settles(tmp_path, fail):
    events = []
    method = FakeMethod(fail=fail)
    config = _config(
        tmp_path,
        profile=ATANT_PROFILE,
        cases=(_benchmark_case("atant"),),
        mark_case_dirty=lambda case, active: events.append(
            (case.artifact_name, active, (tmp_path / case.artifact_name).is_dir())
        ),
    )

    run_ingestion(config, method=method)

    assert events == [
        ("artifact-case-1", True, True),
        ("artifact-case-1", False, True),
    ]


def test_concurrent_worker_dispatch_uses_normalized_cases(tmp_path):
    assigned_workers = []
    method = FakeMethod()
    cases = (
        _benchmark_case("atant", "one"),
        _benchmark_case("atant", "two"),
    )
    config = _config(
        tmp_path,
        profile=ATANT_PROFILE,
        cases=cases,
        workers=2,
        create_llm_for_worker=lambda worker_id: assigned_workers.append(
            worker_id
        ),
    )

    summary = run_ingestion(config, method=method)

    assert summary.succeeded_cases == 2
    assert len(assigned_workers) == 2
    assert all(case.source == "atant" for case in method.run.seen_cases)


class SteppedFakeMethodRun(FakeMethodRun):
    def __init__(self, outcomes: list[object]):
        super().__init__()
        self.outcomes = outcomes
        self.call_count = 0

    def ingest_case(self, case, context):
        self.seen_cases.append(case)
        if self.call_count < len(self.outcomes):
            outcome = self.outcomes[self.call_count]
        else:
            outcome = self.outcomes[-1]
        self.call_count += 1
        if isinstance(outcome, Exception):
            raise outcome
        note = context.case_dir / "fake-note.txt"
        note.write_text("fake method output\n", encoding="utf-8")
        return IngestionCaseResult(
            source=case.source,
            case_id=case.case_id,
            output_dir=context.case_dir,
            processed_count=len(case.turns),
            metrics={"stored_items": len(case.turns)},
        )

    def classify_failure(self, error):
        if isinstance(error, ValueError):
            return FailureDisposition.DEFER_CASE
        return FailureDisposition.TERMINAL_CASE


class SteppedFakeMethod:
    name = "stepped_fake"

    def __init__(self, outcomes: list[object]):
        self.run = SteppedFakeMethodRun(outcomes)
        self.config = None

    def start_run(self, config):
        self.config = config
        return self.run


def test_deferred_immediate_terminal_failure_settles_once(tmp_path):
    output = MagicMock()
    method = SteppedFakeMethod([RuntimeError("immediate terminal")])
    config = _config(
        tmp_path,
        profile=ATANT_PROFILE,
        cases=(_benchmark_case("atant"),),
        output=output,
    )
    object.__setattr__(config, "retry_failed_cases_until_complete", True)
    summary = run_ingestion(config, method=method)

    assert summary.failed_cases == 1
    output.case_failed.assert_called_once()
    settled = output.case_settled.call_args_list
    assert len(settled) == 1
    assert settled[0].kwargs == {"case_id": "case-1", "succeeded": False}


def test_deferred_defer_then_success_settles_once(tmp_path, monkeypatch):
    import time
    monkeypatch.setattr(time, "sleep", lambda _sec: None)
    output = MagicMock()
    method = SteppedFakeMethod([ValueError("transient error"), "success"])
    config = _config(
        tmp_path,
        profile=ATANT_PROFILE,
        cases=(_benchmark_case("atant"),),
        output=output,
    )
    object.__setattr__(config, "retry_failed_cases_until_complete", True)
    object.__setattr__(
        config,
        "deferred_retry_config",
        DeferredRetryConfig(initial_wait_seconds=0.001, max_wait_seconds=0.001),
    )
    summary = run_ingestion(config, method=method)

    assert summary.succeeded_cases == 1
    settled = output.case_settled.call_args_list
    assert len(settled) == 1
    assert settled[0].kwargs == {"case_id": "case-1", "succeeded": True}


def test_deferred_defer_then_terminal_failure_settles_once(tmp_path, monkeypatch):
    import time
    monkeypatch.setattr(time, "sleep", lambda _sec: None)
    output = MagicMock()
    method = SteppedFakeMethod([ValueError("transient error"), RuntimeError("now terminal")])
    config = _config(
        tmp_path,
        profile=ATANT_PROFILE,
        cases=(_benchmark_case("atant"),),
        output=output,
    )
    object.__setattr__(config, "retry_failed_cases_until_complete", True)
    object.__setattr__(
        config,
        "deferred_retry_config",
        DeferredRetryConfig(initial_wait_seconds=0.001, max_wait_seconds=0.001),
    )
    summary = run_ingestion(config, method=method)

    assert summary.failed_cases == 1
    output.case_failed.assert_called_once()
    settled = output.case_settled.call_args_list
    assert len(settled) == 1
    assert settled[0].kwargs == {"case_id": "case-1", "succeeded": False}


def test_deferred_retry_exhaustion_settles_once_and_is_terminal(tmp_path, monkeypatch):
    import time
    monkeypatch.setattr(time, "sleep", lambda _sec: None)
    output = MagicMock()
    method = SteppedFakeMethod([ValueError("transient forever")])
    config = _config(
        tmp_path,
        profile=ATANT_PROFILE,
        cases=(_benchmark_case("atant"),),
        output=output,
    )
    object.__setattr__(config, "retry_failed_cases_until_complete", True)
    object.__setattr__(
        config,
        "deferred_retry_config",
        DeferredRetryConfig(max_attempts=2, initial_wait_seconds=0.001, max_wait_seconds=0.001),
    )
    summary = run_ingestion(config, method=method)

    assert summary.failed_cases == 1
    output.case_failed.assert_called_once()
    assert isinstance(output.case_failed.call_args.kwargs["error"], DeferredRetryLimitError)
    settled = output.case_settled.call_args_list
    assert len(settled) == 1
    assert settled[0].kwargs == {"case_id": "case-1", "succeeded": False}


def test_fake_method_runs_without_four_pass_fields(tmp_path):
    output = MagicMock()
    method = FakeMethod()
    config = IngestionRunConfig(
        source="pure-neutral",
        cases=(
            IngestionCaseInput(
                source="pure-neutral",
                case_id="case-pure-1",
                artifact_name="artifact-case-pure-1",
                turns=(
                    IngestionTurnInput(
                        turn_id="turn-1",
                        source_id="source-1",
                        messages=(
                            IngestionMessage(role="user", content="hello"),
                            IngestionMessage(role="assistant", content="hi"),
                        ),
                    ),
                ),
            ),
        ),
        output_root=tmp_path,
        workers_per_slot=1,
        total_workers=1,
        authentication_slot_count=1,
        case_attempts=1,
        retry_failed_cases_until_complete=False,
        deferred_retry_config=DeferredRetryConfig(),
        create_worker_client=lambda _worker_id: object(),
        output=output,
    )
    summary = run_ingestion(config, method=method)
    assert summary.is_complete
    assert summary.succeeded_cases == 1
    assert not hasattr(config, "model_context_limit") or config.model_context_limit is None
    assert not hasattr(config, "validation_attempts") or config.validation_attempts is None
