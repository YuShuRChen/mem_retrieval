"""Queue-based deferred retry scheduling for ingestion."""

from __future__ import annotations

import hashlib
import heapq
import json
import math
import re
import threading
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Generic, Mapping, Sequence, TypeVar

from src.ingestion.contracts import FailureDisposition, IngestionCaseResult
from src.ingestion.results import CaseRunSummary
from src.ingestion.concurrent_runtime import (
    CancellationState,
    CaseExecutionFailure,
    ConcurrentRunOutcome,
    FatalClassifier,
)
from src.ingestion.errors import (
    CaseNeedsInterventionError,
    CooperativeCancellationError,
    DeferredRetryLimitError,
    FatalIngestionRunError,
)
from src.ingestion.output import IngestionOutput


CaseT = TypeVar("CaseT")
RunCase = Callable[[CaseT, int, int, int | None], IngestionCaseResult]
SuccessCallback = Callable[[CaseT, IngestionCaseResult, int, bool], None]
FailureCallback = Callable[[CaseT, Exception, int, bool], None]

DEFAULT_DEFERRED_INITIAL_WAIT_SECONDS = 120.0
DEFAULT_DEFERRED_BACKOFF_MULTIPLIER = 2.0
DEFAULT_DEFERRED_MAX_WAIT_SECONDS = 600.0
DEFAULT_DEFERRED_MAX_ATTEMPTS = 3
DEFERRED_RETRY_POLICY_VERSION = "fresh_model_output_stall_v3"
DEFAULT_STALL_ATTEMPT_THRESHOLD = 8


def _terminal_failure(_error: Exception) -> FailureDisposition:
    return FailureDisposition.TERMINAL_CASE


def _validate_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    numeric_value = float(value)
    if not math.isfinite(numeric_value):
        raise ValueError(f"{name} must be finite")
    return numeric_value


@dataclass(frozen=True)
class DeferredRetryConfig:
    initial_wait_seconds: float = DEFAULT_DEFERRED_INITIAL_WAIT_SECONDS
    backoff_multiplier: float = DEFAULT_DEFERRED_BACKOFF_MULTIPLIER
    max_wait_seconds: float = DEFAULT_DEFERRED_MAX_WAIT_SECONDS
    # None is intentional: a research run configured to complete every case
    # may keep retrying recoverable provider/output failures until cancelled.
    max_attempts: int | None = DEFAULT_DEFERRED_MAX_ATTEMPTS
    # Model-output failures become needs-intervention after this many
    # deferred attempts without crossing a durable progress boundary.
    # Provider failures remain eligible for retry.
    stall_attempt_threshold: int = DEFAULT_STALL_ATTEMPT_THRESHOLD
    retry_policy_version: str = DEFERRED_RETRY_POLICY_VERSION
    actionable_stall_failure_kinds: frozenset[str] = frozenset({"model_output"})

    def __post_init__(self) -> None:
        initial_wait_seconds = _validate_number(
            "initial_wait_seconds", self.initial_wait_seconds
        )
        backoff_multiplier = _validate_number(
            "backoff_multiplier", self.backoff_multiplier
        )
        max_wait_seconds = _validate_number(
            "max_wait_seconds", self.max_wait_seconds
        )
        if initial_wait_seconds < 0:
            raise ValueError("initial_wait_seconds must be non-negative")
        if backoff_multiplier < 1:
            raise ValueError("backoff_multiplier must be at least one")
        if max_wait_seconds < 0:
            raise ValueError("max_wait_seconds must be non-negative")
        if max_wait_seconds < initial_wait_seconds:
            raise ValueError(
                "max_wait_seconds must be at least initial_wait_seconds"
            )
        if self.max_attempts is not None:
            if isinstance(self.max_attempts, bool) or not isinstance(
                self.max_attempts, int
            ):
                raise TypeError("max_attempts must be an integer or None")
            if self.max_attempts < 1:
                raise ValueError("max_attempts must be at least one")
        if isinstance(self.stall_attempt_threshold, bool) or not isinstance(
            self.stall_attempt_threshold, int
        ):
            raise TypeError("stall_attempt_threshold must be an integer")
        if self.stall_attempt_threshold < 1:
            raise ValueError("stall_attempt_threshold must be at least one")
        if (
            not isinstance(self.retry_policy_version, str)
            or not self.retry_policy_version.strip()
        ):
            raise ValueError("retry_policy_version must be a non-empty string")
        if not isinstance(self.actionable_stall_failure_kinds, frozenset):
            raise TypeError("actionable_stall_failure_kinds must be a frozenset")
        if any(
            not isinstance(kind, str) or not kind.strip()
            for kind in self.actionable_stall_failure_kinds
        ):
            raise ValueError(
                "actionable_stall_failure_kinds must contain non-empty strings"
            )
        object.__setattr__(
            self, "initial_wait_seconds", initial_wait_seconds
        )
        object.__setattr__(
            self, "backoff_multiplier", backoff_multiplier
        )
        object.__setattr__(self, "max_wait_seconds", max_wait_seconds)

    def wait_seconds_for_round(self, deferred_round: int) -> float:
        if deferred_round < 1:
            raise ValueError("deferred_round must be at least one")
        if self.initial_wait_seconds == 0 or self.max_wait_seconds == 0:
            return 0.0
        if self.initial_wait_seconds >= self.max_wait_seconds:
            return self.max_wait_seconds
        if self.backoff_multiplier == 1:
            return self.initial_wait_seconds

        # Determine whether the cap has already been reached before raising
        # the multiplier to a potentially enormous power.  This matters for
        # intentionally unbounded runs: the old calculation overflowed after
        # roughly 1,025 retries even though every later wait is simply capped.
        exponent = deferred_round - 1
        cap_exponent = math.log(
            self.max_wait_seconds / self.initial_wait_seconds,
            self.backoff_multiplier,
        )
        if exponent >= cap_exponent:
            return self.max_wait_seconds
        return min(
            self.initial_wait_seconds
            * self.backoff_multiplier ** exponent,
            self.max_wait_seconds,
        )

    def wait_seconds_for_attempt(self, deferred_attempt: int) -> float:
        return self.wait_seconds_for_round(deferred_attempt)


def _failure_fingerprint(error: BaseException) -> str:
    normalized_message = re.sub(r"\s+", " ", str(error)).strip()
    identity = f"{type(error).__name__}:{normalized_message}"
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16]


class DeferredRetryStateStore:
    """Persist per-case deferred attempts across pod restarts."""

    def __init__(
        self,
        path: Path | None,
        *,
        retry_policy_version: str = DEFERRED_RETRY_POLICY_VERSION,
    ) -> None:
        self.path = path
        self.retry_policy_version = retry_policy_version
        self._cases = self._read_cases()

    def _current_record(self, case_id: str) -> dict[str, Any]:
        record = self._cases.get(case_id, {})
        if record.get("retry_policy_version") != self.retry_policy_version:
            return {}
        return record

    def _read_cases(self) -> dict[str, dict[str, Any]]:
        if self.path is None or not self.path.exists():
            return {}
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            return {}
        cases = payload.get("cases", {}) if isinstance(payload, dict) else {}
        if not isinstance(cases, dict):
            return {}
        return {
            str(case_id): dict(record)
            for case_id, record in cases.items()
            if isinstance(record, dict)
        }

    def _write(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary_path.write_text(
            json.dumps(
                {"version": 1, "cases": self._cases},
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        temporary_path.replace(self.path)

    def attempts_for(self, case_id: str) -> int:
        record = self._current_record(case_id)
        attempts = record.get("deferred_attempts", 0)
        return attempts if isinstance(attempts, int) and attempts > 0 else 0

    def no_progress_attempts_for(self, case_id: str) -> int:
        record = self._current_record(case_id)
        attempts = record.get("no_progress_attempts", 0)
        return attempts if isinstance(attempts, int) and attempts > 0 else 0

    def requires_intervention_for(self, case_id: str) -> bool:
        return bool(
            self._current_record(case_id).get(
                "requires_intervention",
                False,
            )
        )

    def record(
        self,
        *,
        case_id: str,
        fingerprint: str,
        deferred_attempts: int,
        error: BaseException,
        progress_marker: str | None = None,
        blocked_identity: str | None = None,
        failure_kind: str | None = None,
        stall_attempt_threshold: int = 20,
        counts_toward_stall: bool = True,
        force_requires_intervention: bool = False,
    ) -> bool:
        previous = self._current_record(case_id)
        previous_marker = previous.get("progress_marker")
        now = time.time()
        # A new durable progress marker resets the model-output counter. A
        # changed model error alone deliberately does not. Provider failures
        # at the same durable marker are recorded for telemetry without
        # changing the counter; any new durable marker resets the counter.
        # Thus an outage cannot consume a model-repair budget.
        if progress_marker != previous_marker:
            no_progress_attempts = 1 if counts_toward_stall else 0
            no_progress_since = now if counts_toward_stall else None
        elif counts_toward_stall:
            no_progress_attempts = int(previous.get("no_progress_attempts", 0)) + 1
            no_progress_since = previous.get("no_progress_since") or now
        else:
            no_progress_attempts = int(previous.get("no_progress_attempts", 0))
            no_progress_since = previous.get("no_progress_since")
        same_failure_key = (
            fingerprint,
            blocked_identity,
            progress_marker,
        )
        previous_failure_key = (
            previous.get("fingerprint"),
            previous.get("blocked_identity"),
            previous.get("progress_marker"),
        )
        same_fingerprint_attempts = (
            int(previous.get("same_fingerprint_attempts", 0)) + 1
            if previous_failure_key == same_failure_key
            else 1
        )
        was_stalled = bool(previous.get("requires_intervention", False))
        requires_intervention = force_requires_intervention or (
            counts_toward_stall and no_progress_attempts >= stall_attempt_threshold
        )
        self._cases[case_id] = {
            "retry_policy_version": self.retry_policy_version,
            "deferred_attempts": deferred_attempts,
            "error": str(error),
            "error_type": type(error).__name__,
            "fingerprint": fingerprint,
            "progress_marker": progress_marker,
            "blocked_identity": blocked_identity,
            "failure_kind": failure_kind,
            "cached_failure_replays": int(previous.get("cached_failure_replays", 0))
            + int(failure_kind == "cached_output"),
            "fresh_model_output_failures": int(previous.get("fresh_model_output_failures", 0))
            + int(counts_toward_stall and failure_kind == "model_output"),
            "no_progress_attempts": no_progress_attempts,
            "no_progress_since": no_progress_since,
            "same_fingerprint_attempts": same_fingerprint_attempts,
            "requires_intervention": requires_intervention,
        }
        self._write()
        return requires_intervention and not was_stalled

    def clear(self, case_id: str) -> None:
        if self._cases.pop(case_id, None) is not None:
            self._write()


@dataclass(frozen=True)
class _PendingCase(Generic[CaseT]):
    original_index: int
    case: CaseT

    @property
    def case_id(self) -> str:
        return str(getattr(self.case, "case_id", self.case))


class _LocalCancellationState:
    def __init__(self, event: threading.Event | None = None):
        self._event = event or threading.Event()
        self._root_error: BaseException | None = None
        self._lock = threading.Lock()

    @property
    def fatal_event(self) -> threading.Event:
        return self._event

    @property
    def root_fatal_error(self) -> BaseException | None:
        with self._lock:
            return self._root_error

    def set_fatal(self, error: BaseException) -> BaseException:
        with self._lock:
            if self._root_error is None:
                self._root_error = error
            root_error = self._root_error
            self._event.set()
            return root_error


def run_cases_until_complete(
    cases: Sequence[CaseT],
    *,
    run_case: RunCase[CaseT],
    max_workers: int,
    metrics: Mapping[str, Any],
    retry_config: DeferredRetryConfig | None = None,
    retry_state_path: Path | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    log_fn: Callable[[str], None] | None = None,
    output: IngestionOutput | None = None,
    classify_failure: Callable[[Exception], FailureDisposition],
    on_concurrent_start: Callable[[], None] | None = None,
    on_case_success: SuccessCallback[CaseT] | None = None,
    on_case_failure: FailureCallback[CaseT] | None = None,
    fail_fast: bool = False,
    is_fatal_exception: FatalClassifier | None = None,
    cancel_event: threading.Event | None = None,
    cancellation_state: CancellationState | None = None,
    sequential_failure_message: str = (
        "Ingestion aborted due to case failure: {error}"
    ),
    concurrent_failure_message: str = "Worker failure: {error}",
) -> ConcurrentRunOutcome[CaseT]:
    """Execute one attempt per worker assignment and requeue deferred cases.

    Ready cases are FIFO. When an attempt is deferred, its worker is released
    immediately and the case enters a time-ordered cooldown heap. Once ready,
    it is appended to the end of the FIFO queue and may run on any worker.
    """

    if max_workers < 1:
        raise ValueError("max_workers must be at least one")

    retry_config = retry_config or DeferredRetryConfig()
    retry_state = DeferredRetryStateStore(
        retry_state_path,
        retry_policy_version=retry_config.retry_policy_version,
    )
    original_total = len(cases)
    ready = deque(
        _PendingCase(original_index=index, case=case)
        for index, case in enumerate(cases, start=1)
    )
    deferred: list[tuple[float, int, _PendingCase[CaseT]]] = []
    deferred_sequence = 0
    deferred_attempts_by_index: dict[int, int] = {}
    deferred_rounds_completed = 0
    deferred_case_attempts = 0
    unique_deferred_original_indexes: set[int] = set()
    deferred_retry_limit_failures = 0
    needs_intervention_failures = 0
    cached_failure_replays = 0
    fresh_model_output_failures = 0

    successes: list[tuple[int, IngestionCaseResult]] = []
    terminal_failures: list[CaseExecutionFailure[CaseT]] = []
    settled_count = 0
    concurrent = max_workers > 1

    run_state = cancellation_state or _LocalCancellationState(cancel_event)
    run_cancel_event = run_state.fatal_event
    available_workers: deque[int | None] = deque(
        range(max_workers) if concurrent else [None]
    )
    in_flight: dict[
        Future[IngestionCaseResult],
        tuple[_PendingCase[CaseT], int | None],
    ] = {}

    def notify_deferred_queue() -> None:
        if output is None:
            return
        callback = getattr(output, "deferred_queue_updated", None)
        if callback is not None:
            callback(len(deferred))

    def effective_error(error: Exception) -> Exception:
        if isinstance(error, CooperativeCancellationError):
            root_error = run_state.root_fatal_error
            if isinstance(root_error, Exception):
                return root_error
        return error

    def is_fatal(
        error: Exception,
        disposition: FailureDisposition,
    ) -> bool:
        if disposition is FailureDisposition.FATAL_RUN:
            return True
        return bool(
            is_fatal_exception(error)
            if is_fatal_exception is not None
            else isinstance(error, FatalIngestionRunError)
        )

    def promote_deferred(cutoff: float | None = None) -> None:
        deadline = time.monotonic() if cutoff is None else cutoff
        changed = False
        while deferred and deferred[0][0] <= deadline:
            _ready_at, _sequence, pending_case = heapq.heappop(deferred)
            ready.append(pending_case)
            changed = True
        if changed:
            notify_deferred_queue()

    def submit_ready(executor: ThreadPoolExecutor) -> None:
        while ready and available_workers and not run_cancel_event.is_set():
            pending_case = ready.popleft()
            worker_id = available_workers.popleft()
            future = executor.submit(
                run_case,
                pending_case.case,
                pending_case.original_index,
                original_total,
                worker_id,
            )
            in_flight[future] = (pending_case, worker_id)

    if concurrent and on_concurrent_start is not None:
        on_concurrent_start()

    executor = ThreadPoolExecutor(max_workers=max_workers)
    aborting = False
    try:
        while ready or deferred or in_flight:
            if run_cancel_event.is_set():
                root_error = run_state.root_fatal_error
                if isinstance(root_error, BaseException):
                    raise CooperativeCancellationError(
                        "Ingestion run cancellation was requested."
                    ) from root_error
                raise CooperativeCancellationError(
                    "Ingestion run cancellation was requested."
                )

            promote_deferred()
            submit_ready(executor)

            if not in_flight:
                if ready:
                    continue
                if not deferred:
                    break
                next_ready_at = deferred[0][0]
                sleep_fn(max(0.0, next_ready_at - time.monotonic()))
                # A test sleep function may not advance the monotonic clock.
                promote_deferred(cutoff=next_ready_at)
                continue

            timeout = None
            if available_workers and not ready and deferred:
                timeout = max(0.0, deferred[0][0] - time.monotonic())
            done, _pending = wait(
                tuple(in_flight),
                timeout=timeout,
                return_when=FIRST_COMPLETED,
            )
            if not done:
                promote_deferred()
                continue

            for future in done:
                pending_case, worker_id = in_flight.pop(future)
                available_workers.append(worker_id)
                if output is not None and worker_id is not None:
                    output.worker_status(worker_id, "Idle")

                try:
                    result = future.result()
                except Exception as raw_error:
                    error = effective_error(raw_error)
                    original_error = (
                        error.last_error if isinstance(error, CaseNeedsInterventionError) else error
                    )
                    cached_replay = getattr(original_error, "retry_failure_kind", None) == "cached_output"
                    cached_failure_replays += int(cached_replay)
                    fresh_model_output_failures += int(
                        getattr(original_error, "retry_failure_kind", None) == "model_output"
                    )
                    disposition = classify_failure(error)
                    fatal = is_fatal(error, disposition)

                    if fatal or (
                        fail_fast
                        and disposition is not FailureDisposition.DEFER_CASE
                    ):
                        aborting = True
                        root_error = run_state.set_fatal(error)
                        for pending_future in in_flight:
                            pending_future.cancel()
                        message = (
                            concurrent_failure_message
                            if concurrent
                            else sequential_failure_message
                        )
                        raise FatalIngestionRunError(
                            message.format(error=root_error)
                        ) from root_error

                    if disposition is FailureDisposition.DEFER_CASE:
                        fingerprint = _failure_fingerprint(error)
                        failure_kind = getattr(
                            error,
                            "retry_failure_kind",
                            None,
                        )
                        in_memory_attempts = deferred_attempts_by_index.get(
                            pending_case.original_index,
                            0,
                        )
                        persisted_attempts = retry_state.attempts_for(
                            pending_case.case_id,
                        )
                        previous_attempts = max(
                            in_memory_attempts,
                            persisted_attempts,
                        )
                        if (
                            not cached_replay
                            and
                            retry_config.max_attempts is not None
                            and previous_attempts >= retry_config.max_attempts
                        ):
                            deferred_retry_limit_failures += 1
                            limited_error = DeferredRetryLimitError(
                                case_id=pending_case.case_id,
                                max_attempts=retry_config.max_attempts,
                                last_error=error,
                            )
                            settled_count += 1
                            terminal_failures.append(
                                CaseExecutionFailure(
                                    input_index=pending_case.original_index,
                                    case_id=pending_case.case_id,
                                    case=pending_case.case,
                                    error=limited_error,
                                )
                            )
                            if on_case_failure is not None:
                                on_case_failure(
                                    pending_case.case,
                                    limited_error,
                                    settled_count,
                                    concurrent,
                                )
                            if log_fn is not None:
                                log_fn(
                                    "[CASE TERMINAL] "
                                    f"{pending_case.case_id} exhausted "
                                    f"{retry_config.max_attempts} deferred "
                                    "retries."
                                )
                            continue

                        deferred_attempt = previous_attempts + int(not cached_replay)
                        deferred_attempts_by_index[
                            pending_case.original_index
                        ] = deferred_attempt
                        retry_state.record(
                            case_id=pending_case.case_id,
                            fingerprint=fingerprint,
                            deferred_attempts=deferred_attempt,
                            error=error,
                            progress_marker=getattr(
                                error,
                                "retry_progress_marker",
                                None,
                            ),
                            blocked_identity=getattr(
                                error,
                                "retry_blocked_identity",
                                None,
                            ),
                            failure_kind=getattr(
                                error,
                                "retry_failure_kind",
                                None,
                            ),
                            stall_attempt_threshold=(
                                retry_config.stall_attempt_threshold
                            ),
                            counts_toward_stall=(
                                failure_kind
                                in retry_config.actionable_stall_failure_kinds
                            ),
                        )
                        no_progress_attempts = retry_state.no_progress_attempts_for(
                            pending_case.case_id
                        )
                        deferred_case_attempts += 1
                        deferred_rounds_completed = max(
                            deferred_rounds_completed,
                            deferred_attempt,
                        )
                        unique_deferred_original_indexes.add(
                            pending_case.original_index
                        )
                        actionable_stall = (
                            retry_state.requires_intervention_for(
                                pending_case.case_id
                            )
                            and failure_kind
                            in retry_config.actionable_stall_failure_kinds
                        )
                        if actionable_stall:
                            intervention_error = CaseNeedsInterventionError(
                                case_id=pending_case.case_id,
                                no_progress_attempts=no_progress_attempts,
                                progress_marker=getattr(
                                    error,
                                    "retry_progress_marker",
                                    None,
                                ),
                                blocked_identity=getattr(
                                    error,
                                    "retry_blocked_identity",
                                    None,
                                ),
                                last_error=error,
                            )
                            needs_intervention_failures += 1
                            settled_count += 1
                            terminal_failures.append(
                                CaseExecutionFailure(
                                    input_index=pending_case.original_index,
                                    case_id=pending_case.case_id,
                                    case=pending_case.case,
                                    error=intervention_error,
                                )
                            )
                            if on_case_failure is not None:
                                on_case_failure(
                                    pending_case.case,
                                    intervention_error,
                                    settled_count,
                                    concurrent,
                                )
                            intervention_message = (
                                "[CASE NEEDS INTERVENTION] "
                                f"{pending_case.case_id} made no durable "
                                f"progress for {no_progress_attempts} "
                                f"{failure_kind} deferred attempts; stopping "
                                "automatic retries for this case."
                            )
                            if log_fn is not None:
                                log_fn(intervention_message)
                            if output is not None:
                                output.warning(intervention_message)
                            continue

                        wait_seconds = retry_config.wait_seconds_for_attempt(
                            max(1, deferred_attempt)
                        )
                        requested_wait = getattr(error, "retry_after_seconds", 0.0)
                        requested_wait = _validate_number("retry_after_seconds", requested_wait)
                        wait_seconds = max(wait_seconds, requested_wait)
                        deferred_sequence += 1
                        heapq.heappush(
                            deferred,
                            (
                                time.monotonic() + wait_seconds,
                                deferred_sequence,
                                pending_case,
                            ),
                        )
                        if on_case_failure is not None:
                            on_case_failure(
                                pending_case.case,
                                error,
                                deferred_case_attempts,
                                concurrent,
                            )
                        if log_fn is not None:
                            log_fn(
                                "[CASE DEFERRED] "
                                f"{pending_case.case_id} queued for retry "
                                f"(attempt {deferred_attempt}) after "
                                f"{wait_seconds:g} seconds."
                            )
                        notify_deferred_queue()
                        continue

                    settled_count += 1
                    if isinstance(error, CaseNeedsInterventionError):
                        needs_intervention_failures += 1
                        retry_state.record(
                            case_id=pending_case.case_id,
                            fingerprint=_failure_fingerprint(original_error),
                            deferred_attempts=retry_state.attempts_for(pending_case.case_id)
                            + int(not cached_replay),
                            error=error, progress_marker=error.progress_marker,
                            blocked_identity=error.blocked_identity,
                            failure_kind=getattr(original_error, "retry_failure_kind", None),
                            counts_toward_stall=getattr(original_error, "retry_failure_kind", None)
                            in retry_config.actionable_stall_failure_kinds,
                            force_requires_intervention=True,
                            stall_attempt_threshold=retry_config.stall_attempt_threshold,
                        )
                    else:
                        retry_state.clear(pending_case.case_id)
                    terminal_failures.append(
                        CaseExecutionFailure(
                            input_index=pending_case.original_index,
                            case_id=pending_case.case_id,
                            case=pending_case.case,
                            error=error,
                        )
                    )
                    if on_case_failure is not None:
                        on_case_failure(
                            pending_case.case,
                            error,
                            settled_count,
                            concurrent,
                        )
                else:
                    settled_count += 1
                    retry_state.clear(pending_case.case_id)
                    successes.append((pending_case.original_index, result))
                    if on_case_success is not None:
                        on_case_success(
                            pending_case.case,
                            result,
                            settled_count,
                            concurrent,
                        )
    finally:
        executor.shutdown(wait=True, cancel_futures=aborting)

    ordered_successes = tuple(result for _, result in sorted(successes))
    ordered_terminal_failures = tuple(
        sorted(
            terminal_failures,
            key=lambda failure: failure.input_index,
        )
    )
    final_metrics = {
        **dict(metrics),
        "deferred_rounds_completed": deferred_rounds_completed,
        "deferred_case_attempts": deferred_case_attempts,
        "unique_cases_deferred": len(unique_deferred_original_indexes),
        "terminal_case_failures": len(ordered_terminal_failures),
    }
    if deferred_retry_limit_failures:
        final_metrics["deferred_retry_limit_failures"] = (
            deferred_retry_limit_failures
        )
    if needs_intervention_failures:
        final_metrics["needs_intervention_failures"] = (
            needs_intervention_failures
        )
    if cached_failure_replays:
        final_metrics["cached_failure_replays"] = cached_failure_replays
    if fresh_model_output_failures:
        final_metrics["fresh_model_output_failures"] = fresh_model_output_failures
    summary = CaseRunSummary(
        total_cases=original_total,
        succeeded_cases=len(ordered_successes),
        failed_cases=len(ordered_terminal_failures),
        skipped_interactions=sum(
            result.skipped_count for result in ordered_successes
        ),
        processed_interactions=sum(
            result.processed_count for result in ordered_successes
        ),
        metrics=final_metrics,
        failed_case_ids=tuple(
            failure.case_id for failure in ordered_terminal_failures
        ),
    )
    return ConcurrentRunOutcome(
        summary=summary,
        successful_results=ordered_successes,
        case_failures=ordered_terminal_failures,
    )
