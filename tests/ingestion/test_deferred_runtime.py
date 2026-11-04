"""Executable contract for continuing ingestion until cases finish."""

from collections import Counter
from datetime import datetime
from pathlib import Path
import threading

import pytest

from src.ingestion.contracts import FailureDisposition, IngestionCaseResult
from src.ingestion.output import NullIngestionOutput
from src.ingestion.errors import (
    CaseNeedsInterventionError,
    DeferredRetryLimitError,
    FatalIngestionRunError,
    is_fatal_ingestion_exception,
)
from src.ingestion.retry import (
    CaseRetryConfig,
    is_transient_exception,
    run_case_with_retry,
)
from src.llm.errors import (
    LLMAuthenticationError,
    LLMConnectionError,
    LLMRateLimitError,
    LLMTimeoutError,
)


def _default_classify_failure(error: Exception) -> FailureDisposition:
    """Neutral fallback classifier: no method-specific error types.

    Mirrors src.methods.tag_graph.ingestion.failure_policy.classify_case_failure
    minus its TagGraph-specific branches (ExtractionFailure,
    StructuralResponseError) -- none of this file's fakes ever raise those, so
    behavior here is unaffected by that method-specific policy entirely.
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


def _result(case_id: str) -> IngestionCaseResult:
    return IngestionCaseResult(
        source="test",
        case_id=case_id,
        output_dir=Path(case_id),
        processed_count=1,
    )


def test_deferred_retry_config_defaults_and_numeric_normalization():
    from src.ingestion.deferred_runtime import (
        DEFAULT_DEFERRED_BACKOFF_MULTIPLIER,
        DEFAULT_DEFERRED_INITIAL_WAIT_SECONDS,
        DEFAULT_DEFERRED_MAX_ATTEMPTS,
        DEFAULT_DEFERRED_MAX_WAIT_SECONDS,
        DeferredRetryConfig,
    )

    config = DeferredRetryConfig()

    assert config.initial_wait_seconds == (
        DEFAULT_DEFERRED_INITIAL_WAIT_SECONDS
    )
    assert config.backoff_multiplier == (
        DEFAULT_DEFERRED_BACKOFF_MULTIPLIER
    )
    assert config.max_wait_seconds == DEFAULT_DEFERRED_MAX_WAIT_SECONDS
    assert config.max_attempts == DEFAULT_DEFERRED_MAX_ATTEMPTS
    assert isinstance(
        DeferredRetryConfig(initial_wait_seconds=1).initial_wait_seconds,
        float,
    )


def test_retry_state_marks_stall_and_resets_after_durable_progress(tmp_path):
    from src.ingestion.deferred_runtime import DeferredRetryStateStore

    state = DeferredRetryStateStore(tmp_path / "retry-state.json")
    error = RuntimeError("first failure")
    assert not state.record(
        case_id="case-1",
        fingerprint="first",
        deferred_attempts=1,
        error=error,
        progress_marker="turn=t1;stage=concepts;completed=0",
        stall_attempt_threshold=2,
    )
    # A changed error does not hide the lack of durable progress.
    assert state.record(
        case_id="case-1",
        fingerprint="second",
        deferred_attempts=2,
        error=RuntimeError("second failure"),
        progress_marker="turn=t1;stage=concepts;completed=0",
        stall_attempt_threshold=2,
    )
    # A later durable boundary resets the observation counter.
    assert not state.record(
        case_id="case-1",
        fingerprint="third",
        deferred_attempts=3,
        error=RuntimeError("third failure"),
        progress_marker="turn=t2;stage=mapping;completed=1",
        stall_attempt_threshold=2,
    )


def test_provider_failures_do_not_consume_or_reset_model_stall_budget(tmp_path):
    from src.ingestion.deferred_runtime import DeferredRetryStateStore

    state = DeferredRetryStateStore(tmp_path / "retry-state.json")
    assert not state.record(
        case_id="case-1",
        fingerprint="model-1",
        deferred_attempts=1,
        error=RuntimeError("invalid output"),
        progress_marker="completed_turns=3",
        failure_kind="model_output",
        stall_attempt_threshold=2,
        counts_toward_stall=True,
    )
    for attempt in range(2, 12):
        assert not state.record(
            case_id="case-1",
            fingerprint=f"provider-{attempt}",
            deferred_attempts=attempt,
            error=RuntimeError("provider unavailable"),
            progress_marker="completed_turns=3",
            failure_kind="provider",
            stall_attempt_threshold=2,
            counts_toward_stall=False,
        )
        assert state.no_progress_attempts_for("case-1") == 1
        assert not state.requires_intervention_for("case-1")

    assert state.record(
        case_id="case-1",
        fingerprint="model-2",
        deferred_attempts=12,
        error=RuntimeError("invalid output again"),
        progress_marker="completed_turns=3",
        failure_kind="model_output",
        stall_attempt_threshold=2,
        counts_toward_stall=True,
    )


def test_provider_failure_after_durable_progress_resets_model_stall_budget(tmp_path):
    from src.ingestion.deferred_runtime import DeferredRetryStateStore

    state = DeferredRetryStateStore(tmp_path / "retry-state.json")
    state.record(
        case_id="case-1",
        fingerprint="model-1",
        deferred_attempts=1,
        error=RuntimeError("invalid output"),
        progress_marker="completed_turns=3",
        failure_kind="model_output",
        counts_toward_stall=True,
    )
    state.record(
        case_id="case-1",
        fingerprint="provider-1",
        deferred_attempts=2,
        error=RuntimeError("provider unavailable"),
        progress_marker="completed_turns=4",
        failure_kind="provider",
        counts_toward_stall=False,
    )

    assert state.no_progress_attempts_for("case-1") == 0
    assert not state.requires_intervention_for("case-1")


def test_retry_state_policy_version_starts_a_fresh_budget(tmp_path):
    from src.ingestion.deferred_runtime import DeferredRetryStateStore

    path = tmp_path / "retry-state.json"
    old_state = DeferredRetryStateStore(
        path,
        retry_policy_version="old-policy",
    )
    assert not old_state.record(
        case_id="case-1",
        fingerprint="old-failure",
        deferred_attempts=399,
        error=RuntimeError("old failure"),
        progress_marker="completed_turns=10",
        failure_kind="model_output",
        stall_attempt_threshold=2,
    )
    assert old_state.record(
        case_id="case-1",
        fingerprint="old-failure",
        deferred_attempts=400,
        error=RuntimeError("old failure"),
        progress_marker="completed_turns=10",
        failure_kind="model_output",
        stall_attempt_threshold=2,
    )

    new_state = DeferredRetryStateStore(
        path,
        retry_policy_version="new-policy",
    )
    assert new_state.attempts_for("case-1") == 0
    assert new_state.no_progress_attempts_for("case-1") == 0
    assert not new_state.requires_intervention_for("case-1")

    assert not new_state.record(
        case_id="case-1",
        fingerprint="new-failure",
        deferred_attempts=1,
        error=RuntimeError("new failure"),
        progress_marker="completed_turns=10",
        failure_kind="model_output",
        stall_attempt_threshold=2,
    )
    assert new_state.attempts_for("case-1") == 1
    assert new_state.no_progress_attempts_for("case-1") == 1


def test_stage_changes_do_not_reset_no_progress_stall_detection(tmp_path):
    from src.ingestion.deferred_runtime import DeferredRetryStateStore

    state = DeferredRetryStateStore(tmp_path / "retry-state.json")
    assert not state.record(
        case_id="case-1",
        fingerprint="concepts",
        deferred_attempts=1,
        error=RuntimeError("concept failure"),
        progress_marker="completed_turns=3",
        blocked_identity="turn=t4;stage=concepts",
        stall_attempt_threshold=2,
    )
    assert state.record(
        case_id="case-1",
        fingerprint="mapping",
        deferred_attempts=2,
        error=RuntimeError("mapping failure"),
        progress_marker="completed_turns=3",
        blocked_identity="turn=t4;stage=mapping",
        stall_attempt_threshold=2,
    )


def test_same_failure_count_resets_when_a_turn_completes(tmp_path):
    from src.ingestion.deferred_runtime import DeferredRetryStateStore

    state = DeferredRetryStateStore(tmp_path / "retry-state.json")
    for attempt, marker in enumerate(("completed_turns=0", "completed_turns=1"), 1):
        state.record(
            case_id="case-1",
            fingerprint="same-error",
            deferred_attempts=attempt,
            error=RuntimeError("same error"),
            progress_marker=marker,
            blocked_identity="turn=t2;stage=mapping",
        )
    assert state._cases["case-1"]["same_fingerprint_attempts"] == 1


@pytest.mark.parametrize(
    ("kwargs", "error_type", "message"),
    [
        (
            {"initial_wait_seconds": True},
            TypeError,
            "initial_wait_seconds must be a number",
        ),
        (
            {"backoff_multiplier": "2"},
            TypeError,
            "backoff_multiplier must be a number",
        ),
        (
            {"max_wait_seconds": float("inf")},
            ValueError,
            "max_wait_seconds must be finite",
        ),
        (
            {"initial_wait_seconds": float("nan")},
            ValueError,
            "initial_wait_seconds must be finite",
        ),
        (
            {"initial_wait_seconds": -1},
            ValueError,
            "initial_wait_seconds must be non-negative",
        ),
        (
            {"backoff_multiplier": 0.5},
            ValueError,
            "backoff_multiplier must be at least one",
        ),
        (
            {"initial_wait_seconds": 10, "max_wait_seconds": 5},
            ValueError,
            "max_wait_seconds must be at least initial_wait_seconds",
        ),
        (
            {"max_attempts": 0},
            ValueError,
            "max_attempts must be at least one",
        ),
        (
            {"max_attempts": True},
            TypeError,
            "max_attempts must be an integer",
        ),
        (
            {"retry_policy_version": ""},
            ValueError,
            "retry_policy_version must be a non-empty string",
        ),
        (
            {"actionable_stall_failure_kinds": {"model_output"}},
            TypeError,
            "actionable_stall_failure_kinds must be a frozenset",
        ),
    ],
)
def test_deferred_retry_config_rejects_invalid_values(
    kwargs,
    error_type,
    message,
):
    DeferredRetryConfig, _run_cases_until_complete = _runtime_api()

    with pytest.raises(error_type, match=message):
        DeferredRetryConfig(**kwargs)


def test_deferred_retry_config_allows_unbounded_attempts():
    DeferredRetryConfig, _run_cases_until_complete = _runtime_api()
    config = DeferredRetryConfig(max_attempts=None)

    assert config.max_attempts is None


def test_deferred_retry_wait_caps_before_an_unbounded_backoff_can_overflow():
    DeferredRetryConfig, _run_cases_until_complete = _runtime_api()
    config = DeferredRetryConfig(max_attempts=None)

    assert config.wait_seconds_for_attempt(1_025) == config.max_wait_seconds


def test_deferred_case_moves_behind_later_ready_cases():
    _config, run_cases_until_complete = _runtime_api()
    attempts = []

    def run_case(case, _index, _total, _worker_id):
        attempts.append(case)
        if case == "b" and attempts.count("b") == 1:
            raise LLMConnectionError("service unavailable")
        return _result(case)

    outcome = run_cases_until_complete(
        ["a", "b", "c", "d"],
        run_case=run_case,
        max_workers=1,
        metrics={},
        sleep_fn=lambda _seconds: None,
    )

    assert attempts == ["a", "b", "c", "d", "b"]
    assert outcome.summary.succeeded_cases == 4
    assert outcome.summary.failed_cases == 0


def test_successful_cases_are_removed_from_future_rounds():
    _config, run_cases_until_complete = _runtime_api()
    calls = Counter()

    def run_case(case, _index, _total, _worker_id):
        calls[case] += 1
        if case == "retry-me" and calls[case] < 3:
            raise LLMTimeoutError("temporary timeout")
        return _result(case)

    outcome = run_cases_until_complete(
        ["done-once", "retry-me"],
        run_case=run_case,
        max_workers=1,
        metrics={},
        sleep_fn=lambda _seconds: None,
    )

    assert calls["done-once"] == 1
    assert calls["retry-me"] == 3
    assert outcome.summary.succeeded_cases == 2


def test_each_deferred_case_returns_to_end_of_ready_queue():
    _config, run_cases_until_complete = _runtime_api()
    attempts = []
    counts = Counter()

    def run_case(case, _index, _total, _worker_id):
        attempts.append(case)
        counts[case] += 1
        if case in {"b", "d"} and counts[case] == 1:
            raise LLMConnectionError("temporary failure")
        return _result(case)

    run_cases_until_complete(
        ["a", "b", "c", "d", "e"],
        run_case=run_case,
        max_workers=1,
        metrics={},
        sleep_fn=lambda _seconds: None,
    )

    assert attempts == ["a", "b", "c", "d", "e", "b", "d"]


def test_case_can_fail_multiple_rounds_before_succeeding():
    _config, run_cases_until_complete = _runtime_api()
    attempts = 0

    def run_case(case, _index, _total, _worker_id):
        nonlocal attempts
        attempts += 1
        if attempts < 5:
            raise LLMRateLimitError("rate limit")
        return _result(case)

    outcome = run_cases_until_complete(
        ["case-1"],
        run_case=run_case,
        max_workers=1,
        metrics={},
        retry_config=_config(max_attempts=4),
        sleep_fn=lambda _seconds: None,
    )

    assert attempts == 5
    assert outcome.summary.succeeded_cases == 1


def test_case_becomes_terminal_after_bounded_deferred_retries():
    DeferredRetryConfig, run_cases_until_complete = _runtime_api()
    attempts = 0

    def run_case(case, _index, _total, _worker_id):
        nonlocal attempts
        attempts += 1
        raise LLMConnectionError(f"failure variant {attempts}")

    outcome = run_cases_until_complete(
        ["case-1"],
        run_case=run_case,
        max_workers=1,
        metrics={},
        retry_config=DeferredRetryConfig(
            initial_wait_seconds=0,
            backoff_multiplier=1,
            max_wait_seconds=0,
            max_attempts=2,
        ),
        sleep_fn=lambda _seconds: None,
    )

    assert attempts == 3
    assert outcome.summary.succeeded_cases == 0
    assert outcome.summary.failed_case_ids == ("case-1",)
    assert outcome.summary.metrics["deferred_case_attempts"] == 2
    assert outcome.summary.metrics["deferred_retry_limit_failures"] == 1
    assert "exhausted 2 deferred retries" in str(
        outcome.case_failures[0].error
    )


def test_deferred_retry_limit_persists_across_restart(tmp_path):
    DeferredRetryConfig, run_cases_until_complete = _runtime_api()
    retry_state_path = tmp_path / "deferred-state.json"
    config = DeferredRetryConfig(
        initial_wait_seconds=0,
        backoff_multiplier=1,
        max_wait_seconds=0,
        max_attempts=1,
    )
    attempts = 0

    def always_fails(case, _index, _total, _worker_id):
        nonlocal attempts
        attempts += 1
        raise LLMConnectionError("unchanged failure")

    first = run_cases_until_complete(
        ["case-1"],
        run_case=always_fails,
        max_workers=1,
        metrics={},
        retry_config=config,
        retry_state_path=retry_state_path,
        sleep_fn=lambda _seconds: None,
    )
    assert attempts == 2
    assert first.summary.failed_cases == 1

    attempts = 0
    second = run_cases_until_complete(
        ["case-1"],
        run_case=always_fails,
        max_workers=1,
        metrics={},
        retry_config=config,
        retry_state_path=retry_state_path,
        sleep_fn=lambda _seconds: None,
    )

    assert attempts == 1
    assert second.summary.failed_cases == 1
    assert second.summary.metrics["deferred_case_attempts"] == 0
    assert second.summary.metrics["deferred_retry_limit_failures"] == 1

    successful = run_cases_until_complete(
        ["case-1"],
        run_case=lambda case, *_args: _result(case),
        max_workers=1,
        metrics={},
        retry_config=config,
        retry_state_path=retry_state_path,
        sleep_fn=lambda _seconds: None,
    )
    assert successful.summary.succeeded_cases == 1
    assert '"cases": {}' in retry_state_path.read_text(encoding="utf-8")


def test_zero_progress_round_does_not_abort():
    _config, run_cases_until_complete = _runtime_api()
    attempts = 0

    def run_case(case, _index, _total, _worker_id):
        nonlocal attempts
        attempts += 1
        if attempts <= 2:
            raise LLMConnectionError("provider unavailable")
        return _result(case)

    outcome = run_cases_until_complete(
        ["case-1"],
        run_case=run_case,
        max_workers=1,
        metrics={},
        sleep_fn=lambda _seconds: None,
    )

    assert attempts == 3
    assert outcome.summary.succeeded_cases == 1


def test_model_output_stall_becomes_needs_intervention_terminal_failure():
    DeferredRetryConfig, run_cases_until_complete = _runtime_api()
    attempts = 0
    messages = []

    def run_case(case, _index, _total, _worker_id):
        nonlocal attempts
        attempts += 1
        error = LLMTimeoutError("response did not satisfy the schema")
        error.retry_failure_kind = "model_output"
        error.retry_progress_marker = "completed_turns=12"
        error.retry_blocked_identity = "turn=t13;stage=mapping"
        raise error

    outcome = run_cases_until_complete(
        ["case-1"],
        run_case=run_case,
        max_workers=1,
        metrics={},
        retry_config=DeferredRetryConfig(
            initial_wait_seconds=0,
            backoff_multiplier=1,
            max_wait_seconds=0,
            max_attempts=None,
            stall_attempt_threshold=2,
        ),
        sleep_fn=lambda _seconds: None,
        log_fn=messages.append,
    )

    assert attempts == 2
    assert outcome.summary.succeeded_cases == 0
    assert outcome.summary.failed_case_ids == ("case-1",)
    assert outcome.summary.metrics["deferred_case_attempts"] == 2
    assert outcome.summary.metrics["needs_intervention_failures"] == 1
    failure = outcome.case_failures[0].error
    assert isinstance(failure, CaseNeedsInterventionError)
    assert failure.no_progress_attempts == 2
    assert failure.progress_marker == "completed_turns=12"
    assert failure.blocked_identity == "turn=t13;stage=mapping"
    assert messages[-1] == (
        "[CASE NEEDS INTERVENTION] case-1 made no durable progress for 2 "
        "model_output deferred attempts; stopping automatic retries for "
        "this case."
    )


def test_cached_failures_do_not_count_as_fresh_stalls_or_use_retry_budget():
    DeferredRetryConfig, run_cases_until_complete = _runtime_api()
    attempts = 0
    sleeps = []

    def run_case(case, _index, _total, _worker_id):
        nonlocal attempts
        attempts += 1
        error = LLMTimeoutError("saved failure" if attempts <= 3 else "fresh invalid response")
        error.retry_failure_kind = "cached_output" if attempts <= 3 else "model_output"
        error.retry_progress_marker = "completed_turns=12"
        error.retry_blocked_identity = "turn=t13;stage=extraction"
        error.retry_after_seconds = 7.0 if attempts <= 3 else 0.0
        raise error

    outcome = run_cases_until_complete(
        ["case-1"], run_case=run_case, max_workers=1, metrics={},
        retry_config=DeferredRetryConfig(
            initial_wait_seconds=0, max_wait_seconds=0, max_attempts=1,
            stall_attempt_threshold=1,
        ), sleep_fn=sleeps.append,
    )
    assert attempts == 4
    assert all(6.9 < duration <= 7 for duration in sleeps)
    assert isinstance(outcome.case_failures[0].error, CaseNeedsInterventionError)
    assert outcome.case_failures[0].error.no_progress_attempts == 1
    assert outcome.summary.metrics["cached_failure_replays"] == 3
    assert outcome.summary.metrics["fresh_model_output_failures"] == 1


def test_cached_replay_telemetry_survives_restart_without_consuming_stall(tmp_path):
    from src.ingestion.deferred_runtime import DeferredRetryStateStore
    path = tmp_path / "retry.json"
    state = DeferredRetryStateStore(path)
    for kind in ("model_output", "cached_output", "cached_output"):
        state.record(
            case_id="case-1", fingerprint="same", deferred_attempts=1,
            error=RuntimeError("bad output"), progress_marker="completed_turns=1",
            blocked_identity="turn=t2;stage=extraction", failure_kind=kind,
            stall_attempt_threshold=2, counts_toward_stall=kind == "model_output",
        )
    resumed = DeferredRetryStateStore(path)
    assert resumed.no_progress_attempts_for("case-1") == 1
    assert not resumed.requires_intervention_for("case-1")
    import json
    record = json.loads(path.read_text())["cases"]["case-1"]
    assert record["cached_failure_replays"] == 2
    assert record["fresh_model_output_failures"] == 1


def test_provider_stall_remains_retryable_after_stall_threshold():
    DeferredRetryConfig, run_cases_until_complete = _runtime_api()
    attempts = 0

    def run_case(case, _index, _total, _worker_id):
        nonlocal attempts
        attempts += 1
        if attempts <= 3:
            error = LLMConnectionError("provider unavailable")
            error.retry_failure_kind = "provider"
            error.retry_progress_marker = "completed_turns=12"
            raise error
        return _result(case)

    outcome = run_cases_until_complete(
        ["case-1"],
        run_case=run_case,
        max_workers=1,
        metrics={},
        retry_config=DeferredRetryConfig(
            initial_wait_seconds=0,
            backoff_multiplier=1,
            max_wait_seconds=0,
            max_attempts=None,
            stall_attempt_threshold=2,
        ),
        sleep_fn=lambda _seconds: None,
    )

    assert attempts == 4
    assert outcome.summary.succeeded_cases == 1
    assert "needs_intervention_failures" not in outcome.summary.metrics


def test_deferred_case_keeps_original_index_and_total():
    _config, run_cases_until_complete = _runtime_api()
    calls = []
    attempts = Counter()

    def run_case(case, index, total, _worker_id):
        calls.append((case, index, total))
        attempts[case] += 1
        if case == "b" and attempts[case] == 1:
            raise LLMTimeoutError("timeout")
        return _result(case)

    run_cases_until_complete(
        ["a", "b", "c"],
        run_case=run_case,
        max_workers=1,
        metrics={},
        sleep_fn=lambda _seconds: None,
    )

    assert calls == [
        ("a", 1, 3),
        ("b", 2, 3),
        ("c", 3, 3),
        ("b", 2, 3),
    ]


def test_waits_once_between_deferred_rounds():
    DeferredRetryConfig, run_cases_until_complete = _runtime_api()
    sleeps = []
    attempts = 0

    def run_case(case, _index, _total, _worker_id):
        nonlocal attempts
        attempts += 1
        if attempts < 4:
            raise LLMConnectionError("service unavailable")
        return _result(case)

    run_cases_until_complete(
        ["case-1"],
        run_case=run_case,
        max_workers=1,
        metrics={},
        retry_config=DeferredRetryConfig(
            initial_wait_seconds=120,
            backoff_multiplier=2,
            max_wait_seconds=600,
        ),
        sleep_fn=sleeps.append,
    )

    assert sleeps == pytest.approx([120, 240, 480], abs=0.01)


def test_no_wait_after_final_success():
    DeferredRetryConfig, run_cases_until_complete = _runtime_api()
    sleeps = []
    attempts = 0

    def run_case(case, _index, _total, _worker_id):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise LLMConnectionError("service unavailable")
        return _result(case)

    run_cases_until_complete(
        ["case-1"],
        run_case=run_case,
        max_workers=1,
        metrics={},
        retry_config=DeferredRetryConfig(initial_wait_seconds=5),
        sleep_fn=sleeps.append,
    )

    assert sleeps == pytest.approx([5], abs=0.01)


def test_deferred_wait_is_capped():
    DeferredRetryConfig, run_cases_until_complete = _runtime_api()
    sleeps = []
    attempts = 0

    def run_case(case, _index, _total, _worker_id):
        nonlocal attempts
        attempts += 1
        if attempts <= 4:
            raise LLMConnectionError("service unavailable")
        return _result(case)

    run_cases_until_complete(
        ["case-1"],
        run_case=run_case,
        max_workers=1,
        metrics={},
        retry_config=DeferredRetryConfig(
            initial_wait_seconds=120,
            backoff_multiplier=2,
            max_wait_seconds=300,
            max_attempts=4,
        ),
        sleep_fn=sleeps.append,
    )

    assert sleeps == pytest.approx([120, 240, 300, 300], abs=0.01)


def test_each_failed_case_starts_its_own_deferred_wait():
    DeferredRetryConfig, run_cases_until_complete = _runtime_api()
    sleeps = []
    calls = Counter()
    cases = [f"case-{index}" for index in range(20)]

    def run_case(case, _index, _total, _worker_id):
        calls[case] += 1
        if calls[case] == 1:
            raise LLMConnectionError("service unavailable")
        return _result(case)

    outcome = run_cases_until_complete(
        cases,
        run_case=run_case,
        max_workers=1,
        metrics={},
        retry_config=DeferredRetryConfig(initial_wait_seconds=30),
        sleep_fn=sleeps.append,
    )

    assert sleeps == pytest.approx([30] * len(cases), abs=0.01)
    assert outcome.summary.succeeded_cases == 20


def test_deferred_queue_count_is_reported_without_occupying_worker():
    _config, run_cases_until_complete = _runtime_api()
    from src.ingestion.output import NullIngestionOutput

    class RecordingOutput(NullIngestionOutput):
        def __init__(self):
            self.queue_counts = []
            self.worker_statuses = []

        def deferred_queue_updated(self, deferred):
            self.queue_counts.append(deferred)

        def worker_status(self, worker_id, message):
            self.worker_statuses.append((worker_id, message))

    output = RecordingOutput()
    attempts = Counter()

    def run_case(case, _index, _total, _worker_id):
        attempts[case] += 1
        if case == "retry" and attempts[case] == 1:
            raise LLMConnectionError("temporary failure")
        return _result(case)

    run_cases_until_complete(
        ["retry", "later"],
        run_case=run_case,
        max_workers=2,
        metrics={},
        sleep_fn=lambda _seconds: None,
        output=output,
    )

    assert output.queue_counts == [1, 0]
    assert (0, "Idle") in output.worker_statuses


def test_failed_case_releases_worker_for_later_cases():
    _config, run_cases_until_complete = _runtime_api()
    later_case_ran = threading.Event()
    failed_once = threading.Event()
    events = []

    def run_case(case, _index, _total, _worker_id):
        events.append(f"attempt:{case}")
        if case == "failing" and not failed_once.is_set():
            failed_once.set()
            raise LLMConnectionError("temporary failure")
        if case == "later":
            later_case_ran.set()
        return _result(case)

    run_cases_until_complete(
        ["failing", "later"],
        run_case=run_case,
        max_workers=1,
        metrics={},
        sleep_fn=lambda _seconds: events.append("cooldown"),
    )

    assert later_case_ran.is_set()
    assert events == [
        "attempt:failing",
        "attempt:later",
        "cooldown",
        "attempt:failing",
    ]


def test_deferred_retry_starts_while_another_initial_case_is_running():
    DeferredRetryConfig, run_cases_until_complete = _runtime_api()
    long_case_started = threading.Event()
    deferred_retry_started = threading.Event()
    attempts = Counter()

    def run_case(case, _index, _total, _worker_id):
        attempts[case] += 1
        if case == "retry":
            assert long_case_started.wait(timeout=1)
            if attempts[case] == 1:
                raise LLMConnectionError("temporary failure")
            deferred_retry_started.set()
            return _result(case)
        long_case_started.set()
        assert deferred_retry_started.wait(timeout=1)
        return _result(case)

    outcome = run_cases_until_complete(
        ["retry", "long"],
        run_case=run_case,
        max_workers=2,
        metrics={},
        retry_config=DeferredRetryConfig(
            initial_wait_seconds=0,
            backoff_multiplier=1,
            max_wait_seconds=0,
        ),
        sleep_fn=lambda _seconds: None,
    )

    assert attempts == Counter({"retry": 2, "long": 1})
    assert outcome.summary.succeeded_cases == 2


def test_callbacks_receive_original_cases_across_deferred_attempts():
    _config, run_cases_until_complete = _runtime_api()
    attempts = Counter()
    successes = []
    failures = []

    def run_case(case, _index, _total, _worker_id):
        attempts[case] += 1
        if case == "b" and attempts[case] == 1:
            raise LLMConnectionError("temporary failure")
        return _result(case)

    run_cases_until_complete(
        ["a", "b", "c"],
        run_case=run_case,
        max_workers=1,
        metrics={},
        sleep_fn=lambda _seconds: None,
        on_case_success=lambda case, *_args: successes.append(case),
        on_case_failure=lambda case, *_args: failures.append(case),
    )

    assert successes == ["a", "c", "b"]
    assert failures == ["b"]


def test_terminal_case_failure_does_not_stop_other_cases():
    _config, run_cases_until_complete = _runtime_api()
    attempts = []

    def run_case(case, _index, _total, _worker_id):
        attempts.append(case)
        if case == "invalid":
            raise ValueError("invalid benchmark input")
        return _result(case)

    outcome = run_cases_until_complete(
        ["good-1", "invalid", "good-2"],
        run_case=run_case,
        max_workers=1,
        metrics={},
        sleep_fn=lambda _seconds: None,
    )

    assert attempts == ["good-1", "invalid", "good-2"]
    assert outcome.summary.succeeded_cases == 2
    assert outcome.summary.failed_cases == 1
    assert outcome.summary.failed_case_ids == ("invalid",)
    assert len(outcome.case_failures) == 1
    assert outcome.case_failures[0].case == "invalid"
    assert isinstance(outcome.case_failures[0].error, ValueError)
    assert attempts.count("invalid") == 1


def test_terminal_only_failure_does_not_trigger_sleep():
    _config, run_cases_until_complete = _runtime_api()
    sleeps = []

    def run_case(case, _index, _total, _worker_id):
        if case == "invalid":
            raise ValueError("invalid benchmark input")
        return _result(case)

    outcome = run_cases_until_complete(
        ["good", "invalid"],
        run_case=run_case,
        max_workers=1,
        metrics={},
        sleep_fn=sleeps.append,
    )

    assert sleeps == []
    assert outcome.summary.succeeded_cases == 1
    assert outcome.summary.failed_case_ids == ("invalid",)


def test_deferred_and_terminal_failures_are_handled_separately():
    DeferredRetryConfig, run_cases_until_complete = _runtime_api()
    attempts = Counter()

    def run_case(case, _index, _total, _worker_id):
        attempts[case] += 1
        if case == "temporary" and attempts[case] == 1:
            raise LLMTimeoutError("temporary")
        if case == "invalid":
            raise ValueError("invalid data")
        return _result(case)

    outcome = run_cases_until_complete(
        ["good", "temporary", "invalid"],
        run_case=run_case,
        max_workers=1,
        metrics={},
        retry_config=DeferredRetryConfig(
            initial_wait_seconds=0,
            backoff_multiplier=1,
            max_wait_seconds=0,
        ),
        sleep_fn=lambda _seconds: None,
    )

    assert attempts["good"] == 1
    assert attempts["temporary"] == 2
    assert attempts["invalid"] == 1
    assert outcome.summary.succeeded_cases == 2
    assert outcome.summary.failed_cases == 1
    assert outcome.summary.failed_case_ids == ("invalid",)


def test_scheduler_reports_round_metrics_without_mutating_input():
    DeferredRetryConfig, run_cases_until_complete = _runtime_api()
    attempts = Counter()
    metrics = {"existing_metric": 7}

    def run_case(case, _index, _total, _worker_id):
        attempts[case] += 1
        if case == "b" and attempts[case] == 1:
            raise LLMTimeoutError("temporary")
        if case == "c" and attempts[case] <= 2:
            raise LLMConnectionError("temporary")
        if case == "d":
            raise ValueError("invalid case")
        return _result(case)

    outcome = run_cases_until_complete(
        ["a", "b", "c", "d"],
        run_case=run_case,
        max_workers=1,
        metrics=metrics,
        retry_config=DeferredRetryConfig(
            initial_wait_seconds=0,
            backoff_multiplier=1,
            max_wait_seconds=0,
        ),
        sleep_fn=lambda _seconds: None,
        log_fn=lambda _message: None,
    )

    assert metrics == {"existing_metric": 7}
    assert outcome.summary.metrics == {
        "existing_metric": 7,
        "deferred_rounds_completed": 2,
        "deferred_case_attempts": 3,
        "unique_cases_deferred": 2,
        "terminal_case_failures": 1,
    }


def test_scheduler_logs_independent_case_deferral():
    DeferredRetryConfig, run_cases_until_complete = _runtime_api()
    attempts = 0
    messages = []

    def run_case(case, _index, _total, _worker_id):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise LLMTimeoutError("temporary")
        return _result(case)

    run_cases_until_complete(
        ["case-1"],
        run_case=run_case,
        max_workers=1,
        metrics={},
        retry_config=DeferredRetryConfig(
            initial_wait_seconds=0,
            backoff_multiplier=1,
            max_wait_seconds=0,
        ),
        sleep_fn=lambda _seconds: None,
        log_fn=messages.append,
    )

    assert messages == [
        "[CASE DEFERRED] case-1 queued for retry "
        "(attempt 1) after 0 seconds."
    ]


def test_scheduler_logs_each_successive_case_deferral():
    DeferredRetryConfig, run_cases_until_complete = _runtime_api()
    attempts = 0
    messages = []

    def run_case(case, _index, _total, _worker_id):
        nonlocal attempts
        attempts += 1
        if attempts <= 2:
            raise LLMConnectionError("temporary")
        return _result(case)

    run_cases_until_complete(
        ["case-1"],
        run_case=run_case,
        max_workers=1,
        metrics={},
        retry_config=DeferredRetryConfig(
            initial_wait_seconds=0,
            backoff_multiplier=1,
            max_wait_seconds=0,
        ),
        sleep_fn=lambda _seconds: None,
        log_fn=messages.append,
    )

    assert messages == [
        "[CASE DEFERRED] case-1 queued for retry "
        "(attempt 1) after 0 seconds.",
        "[CASE DEFERRED] case-1 queued for retry "
        "(attempt 2) after 0 seconds.",
    ]


def test_provider_failures_do_not_emit_model_output_stall_warning():
    DeferredRetryConfig, run_cases_until_complete = _runtime_api()
    attempts = 0

    class RecordingOutput(NullIngestionOutput):
        def __init__(self):
            self.warnings = []

        def warning(self, message: str) -> None:
            self.warnings.append(message)

    output = RecordingOutput()

    def run_case(case, _index, _total, _worker_id):
        nonlocal attempts
        attempts += 1
        if attempts <= 2:
            error = LLMTimeoutError("temporary")
            error.retry_failure_kind = "provider"
            raise error
        return _result(case)

    run_cases_until_complete(
        ["case-1"],
        run_case=run_case,
        max_workers=1,
        metrics={},
        output=output,
        retry_config=DeferredRetryConfig(
            initial_wait_seconds=0,
            backoff_multiplier=1,
            max_wait_seconds=0,
            stall_attempt_threshold=2,
        ),
        sleep_fn=lambda _seconds: None,
    )

    assert output.warnings == []


def test_empty_input_reports_zero_scheduler_metrics():
    _config, run_cases_until_complete = _runtime_api()

    outcome = run_cases_until_complete(
        [],
        run_case=lambda *_args: pytest.fail("no case should run"),
        max_workers=1,
        metrics={},
        log_fn=lambda _message: None,
    )

    assert outcome.summary.metrics == {
        "deferred_rounds_completed": 0,
        "deferred_case_attempts": 0,
        "unique_cases_deferred": 0,
        "terminal_case_failures": 0,
    }


def test_custom_classifier_can_defer_otherwise_terminal_error():
    _config, run_cases_until_complete = _runtime_api()
    attempts = 0

    def run_case(case, _index, _total, _worker_id):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise ValueError("retry for test")
        return _result(case)

    outcome = run_cases_until_complete(
        ["case-1"],
        run_case=run_case,
        max_workers=1,
        metrics={},
        sleep_fn=lambda _seconds: None,
        classify_failure=lambda _error: (
            FailureDisposition.DEFER_CASE
        ),
    )

    assert attempts == 2
    assert outcome.summary.succeeded_cases == 1


@pytest.mark.parametrize("workers", [1, 2])
def test_authentication_failure_aborts_without_deferred_retry(workers):
    _config, run_cases_until_complete = _runtime_api()
    attempts = []

    def run_case(case, _index, _total, _worker_id):
        attempts.append(case)
        raise LLMAuthenticationError("invalid API key")

    with pytest.raises(FatalIngestionRunError, match="invalid API key"):
        run_cases_until_complete(
            ["first", "second"],
            run_case=run_case,
            max_workers=workers,
            metrics={},
            sleep_fn=lambda _seconds: None,
            is_fatal_exception=is_fatal_ingestion_exception,
        )

    assert attempts.count("first") == 1
    assert len(attempts) <= 2


def test_case_is_deferred_only_after_immediate_attempts_are_exhausted():
    _config, run_cases_until_complete = _runtime_api()
    raw_attempts = 0
    round_waits = []

    def ingestion_operation():
        nonlocal raw_attempts
        raw_attempts += 1
        if raw_attempts < 4:
            raise LLMConnectionError("connection error")
        return _result("case-1")

    def run_case(case, _index, _total, _worker_id):
        return run_case_with_retry(
            ingestion_operation,
            case_id=case,
            config=CaseRetryConfig(
                max_attempts=2,
                initial_wait_seconds=1,
                max_wait_seconds=1,
            ),
            is_transient_fn=is_transient_exception,
            sleep_fn=lambda _seconds: None,
        )

    outcome = run_cases_until_complete(
        ["case-1"],
        run_case=run_case,
        max_workers=1,
        metrics={},
        sleep_fn=round_waits.append,
    )

    assert raw_attempts == 4
    assert len(round_waits) == 1
    assert outcome.summary.succeeded_cases == 1


def test_keyboard_interrupt_is_not_converted_into_case_failure():
    _config, run_cases_until_complete = _runtime_api()
    attempted = []

    def run_case(case, _index, _total, _worker_id):
        attempted.append(case)
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run_cases_until_complete(
            ["case-1", "case-2"],
            run_case=run_case,
            max_workers=1,
            metrics={},
            sleep_fn=lambda _seconds: None,
        )

    assert attempted == ["case-1"]


def test_classify_failure_must_be_required_not_defaulted_to_always_terminal():
    """Desired end-state contract (tests-first, expected RED against current
    code): a generic runtime cannot know any specific method's failure
    policy, so classify_failure must be a required keyword-only argument on
    run_cases_until_complete -- never silently defaulted to an
    always-TERMINAL_CASE fallback that would quietly convert every
    deferrable/transient failure into an unretried terminal one for any
    future caller that forgets to pass it explicitly.

    Every current call site already passes classify_failure explicitly
    (production: src/ingestion/runtime.py:184 via
    method_run.classify_failure; every test call site in this file and in
    tests/methods/tag_graph/ingestion/test_deferred_runtime_resume.py via
    the local _runtime_api() wrapper's kwargs.setdefault), so removing the
    default is expected to be a zero-behavior-change tightening once it
    lands -- this test only pins the (currently unmet) contract itself.
    """
    import inspect

    from src.ingestion.deferred_runtime import run_cases_until_complete as real_run_cases_until_complete

    sig = inspect.signature(real_run_cases_until_complete)
    param = sig.parameters["classify_failure"]
    assert param.default is inspect.Parameter.empty, (
        f"classify_failure must be a required keyword-only argument with no "
        f"default, but it currently defaults to {param.default!r}"
    )
