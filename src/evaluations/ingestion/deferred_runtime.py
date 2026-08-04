"""Queue-based deferred retry scheduling for benchmark ingestion."""

from __future__ import annotations

import heapq
import math
import threading
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from typing import Any, Callable, Generic, Mapping, Sequence, TypeVar

from src.evaluations.benchmarking.contracts import IngestionCaseResult
from src.evaluations.benchmarking.runtime_contracts import CaseRunSummary
from src.evaluations.ingestion.concurrent_runtime import (
    CancellationState,
    CaseExecutionFailure,
    ConcurrentRunOutcome,
    FatalClassifier,
)
from src.evaluations.ingestion.errors import FatalIngestionRunError
from src.evaluations.ingestion.failure_policy import (
    FailureDisposition,
    classify_case_failure,
)
from src.evaluations.ingestion.output import IngestionOutput
from src.methods.tag_graph.ingestion.circuit_breaker import (
    CooperativeCancellationError,
)


CaseT = TypeVar("CaseT")
RunCase = Callable[[CaseT, int, int, int | None], IngestionCaseResult]
SuccessCallback = Callable[[CaseT, IngestionCaseResult, int, bool], None]
FailureCallback = Callable[[CaseT, Exception, int, bool], None]

DEFAULT_DEFERRED_INITIAL_WAIT_SECONDS = 120.0
DEFAULT_DEFERRED_BACKOFF_MULTIPLIER = 2.0
DEFAULT_DEFERRED_MAX_WAIT_SECONDS = 600.0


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
        wait_seconds = (
            self.initial_wait_seconds
            * self.backoff_multiplier ** (deferred_round - 1)
        )
        return min(wait_seconds, self.max_wait_seconds)

    def wait_seconds_for_attempt(self, deferred_attempt: int) -> float:
        return self.wait_seconds_for_round(deferred_attempt)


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
    sleep_fn: Callable[[float], None] = time.sleep,
    log_fn: Callable[[str], None] | None = None,
    output: IngestionOutput | None = None,
    classify_failure: Callable[[Exception], FailureDisposition] = (
        classify_case_failure
    ),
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
                        deferred_attempt = (
                            deferred_attempts_by_index.get(
                                pending_case.original_index, 0
                            )
                            + 1
                        )
                        deferred_attempts_by_index[
                            pending_case.original_index
                        ] = deferred_attempt
                        wait_seconds = retry_config.wait_seconds_for_attempt(
                            deferred_attempt
                        )
                        deferred_sequence += 1
                        heapq.heappush(
                            deferred,
                            (
                                time.monotonic() + wait_seconds,
                                deferred_sequence,
                                pending_case,
                            ),
                        )
                        deferred_case_attempts += 1
                        deferred_rounds_completed = max(
                            deferred_rounds_completed,
                            deferred_attempt,
                        )
                        unique_deferred_original_indexes.add(
                            pending_case.original_index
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
                    if output is not None:
                        output.case_settled(
                            case_id=pending_case.case_id,
                            succeeded=False,
                        )
                else:
                    settled_count += 1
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
