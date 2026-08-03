"""Per-case deferred retry scheduling for benchmark ingestion."""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Generic, Mapping, Sequence, TypeVar

from src.evaluations.benchmarking.contracts import IngestionCaseResult
from src.evaluations.benchmarking.runtime_contracts import CaseRunSummary
from src.evaluations.ingestion.concurrent_runtime import (
    CancellationState,
    CaseExecutionFailure,
    ConcurrentRunOutcome,
    FatalClassifier,
    run_cases_concurrently,
)
from src.evaluations.ingestion.failure_policy import (
    FailureDisposition,
    classify_case_failure,
)
from src.evaluations.ingestion.output import IngestionOutput


CaseT = TypeVar("CaseT")
RunCase = Callable[
    [CaseT, int, int, int | None],
    IngestionCaseResult,
]
SuccessCallback = Callable[
    [CaseT, IngestionCaseResult, int, bool],
    None,
]
FailureCallback = Callable[
    [CaseT, Exception, int, bool],
    None,
]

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
            "initial_wait_seconds",
            self.initial_wait_seconds,
        )
        backoff_multiplier = _validate_number(
            "backoff_multiplier",
            self.backoff_multiplier,
        )
        max_wait_seconds = _validate_number(
            "max_wait_seconds",
            self.max_wait_seconds,
        )
        if initial_wait_seconds < 0:
            raise ValueError(
                "initial_wait_seconds must be non-negative"
            )
        if backoff_multiplier < 1:
            raise ValueError(
                "backoff_multiplier must be at least one"
            )
        if max_wait_seconds < 0:
            raise ValueError(
                "max_wait_seconds must be non-negative"
            )
        if max_wait_seconds < initial_wait_seconds:
            raise ValueError(
                "max_wait_seconds must be at least initial_wait_seconds"
            )
        object.__setattr__(
            self,
            "initial_wait_seconds",
            initial_wait_seconds,
        )
        object.__setattr__(
            self,
            "backoff_multiplier",
            backoff_multiplier,
        )
        object.__setattr__(
            self,
            "max_wait_seconds",
            max_wait_seconds,
        )

    def wait_seconds_for_round(self, deferred_round: int) -> float:
        if deferred_round < 1:
            raise ValueError(
                "deferred_round must be at least one"
            )
        wait = (
            self.initial_wait_seconds
            * self.backoff_multiplier
            ** (deferred_round - 1)
        )
        return min(wait, self.max_wait_seconds)

    def wait_seconds_for_attempt(self, deferred_attempt: int) -> float:
        """Return one case's cooldown before a deferred retry attempt."""

        return self.wait_seconds_for_round(deferred_attempt)


@dataclass(frozen=True)
class _PendingCase(Generic[CaseT]):
    original_index: int
    case: CaseT

    @property
    def case_id(self) -> str:
        return str(getattr(self.case, "case_id", self.case))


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
    classify_failure: Callable[
        [Exception],
        FailureDisposition,
    ] = classify_case_failure,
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
    """Retry each deferred case independently until it settles.

    A case starts its deferred cooldown as soon as its current execution
    fails. It does not wait for unrelated cases in the initial batch (or in
    any later retry generation) to finish first.
    """

    retry_config = retry_config or DeferredRetryConfig()
    original_total = len(cases)
    pending_cases = [
        _PendingCase(original_index=index, case=case)
        for index, case in enumerate(cases, start=1)
    ]
    scheduler_lock = threading.Lock()
    deferred_rounds_completed = 0
    deferred_case_attempts = 0
    unique_deferred_original_indexes: set[int] = set()

    def run_pending_case(
        pending_case: _PendingCase[CaseT],
        _input_index: int,
        _input_total: int,
        worker_id: int | None,
    ) -> IngestionCaseResult:
        nonlocal deferred_rounds_completed, deferred_case_attempts

        deferred_attempt = 0
        try:
            while True:
                try:
                    return run_case(
                        pending_case.case,
                        pending_case.original_index,
                        original_total,
                        worker_id,
                    )
                except Exception as error:
                    disposition = classify_failure(error)
                    if disposition is not FailureDisposition.DEFER_CASE:
                        raise

                    deferred_attempt += 1
                    wait_seconds = retry_config.wait_seconds_for_attempt(
                        deferred_attempt
                    )
                    with scheduler_lock:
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
                            max_workers > 1,
                        )

                    if log_fn is not None:
                        log_fn(
                            "[CASE DEFERRED] "
                            f"{pending_case.case_id} will retry "
                            f"independently (attempt {deferred_attempt}) "
                            f"after {wait_seconds:g} seconds."
                        )

                    if output is not None and worker_id is not None:
                        wait_deadline = (
                            time.monotonic() + max(0.0, wait_seconds)
                        )

                        def deferred_status(
                            *,
                            deadline: float = wait_deadline,
                            attempt: int = deferred_attempt,
                        ) -> str:
                            remaining = max(
                                0,
                                math.ceil(deadline - time.monotonic()),
                            )
                            return (
                                f"[{pending_case.original_index}/"
                                f"{original_total}] "
                                f"{pending_case.case_id} - deferred retry "
                                f"{attempt}. Waiting {remaining}s..."
                            )

                        output.worker_status(
                            worker_id,
                            deferred_status,
                        )

                    sleep_fn(wait_seconds)
        finally:
            if output is not None and worker_id is not None:
                output.worker_status(worker_id, "Idle")

    def pending_success_callback(
        pending_case: _PendingCase[CaseT],
        result: IngestionCaseResult,
        completed: int,
        concurrent: bool,
    ) -> None:
        if on_case_success is not None:
            on_case_success(
                pending_case.case,
                result,
                completed,
                concurrent,
            )

    def pending_failure_callback(
        pending_case: _PendingCase[CaseT],
        error: Exception,
        completed: int,
        concurrent: bool,
    ) -> None:
        if on_case_failure is not None:
            on_case_failure(
                pending_case.case,
                error,
                completed,
                concurrent,
            )

    def effective_fatal_classifier(error: BaseException) -> bool:
        if isinstance(error, Exception):
            if classify_failure(error) is FailureDisposition.FATAL_RUN:
                return True
        return (
            is_fatal_exception(error)
            if is_fatal_exception is not None
            else False
        )

    run_outcome = run_cases_concurrently(
        pending_cases,
        run_case=run_pending_case,
        max_workers=max_workers,
        metrics=metrics,
        on_concurrent_start=on_concurrent_start,
        on_case_success=pending_success_callback,
        on_case_failure=pending_failure_callback,
        fail_fast=fail_fast,
        is_fatal_exception=effective_fatal_classifier,
        cancel_event=cancel_event,
        cancellation_state=cancellation_state,
        sequential_failure_message=sequential_failure_message,
        concurrent_failure_message=concurrent_failure_message,
    )

    ordered_successes = run_outcome.successful_results
    ordered_terminal_failures = tuple(
        CaseExecutionFailure(
            input_index=failure.case.original_index,
            case_id=failure.case_id,
            case=failure.case.case,
            error=failure.error,
        )
        for failure in run_outcome.case_failures
    )
    if output is not None:
        for failure in ordered_terminal_failures:
            output.case_settled(
                case_id=failure.case_id,
                succeeded=False,
            )
    scheduler_metrics = {
        "deferred_rounds_completed": deferred_rounds_completed,
        "deferred_case_attempts": deferred_case_attempts,
        "unique_cases_deferred": len(
            unique_deferred_original_indexes
        ),
        "terminal_case_failures": len(
            ordered_terminal_failures
        ),
    }
    final_metrics = {
        **dict(metrics),
        **scheduler_metrics,
    }
    summary = CaseRunSummary(
        total_cases=original_total,
        succeeded_cases=len(ordered_successes),
        failed_cases=len(ordered_terminal_failures),
        skipped_interactions=sum(
            result.skipped_count
            for result in ordered_successes
        ),
        processed_interactions=sum(
            result.processed_count
            for result in ordered_successes
        ),
        metrics=final_metrics,
        failed_case_ids=tuple(
            failure.case_id
            for failure in ordered_terminal_failures
        ),
    )
    return ConcurrentRunOutcome(
        summary=summary,
        successful_results=ordered_successes,
        case_failures=ordered_terminal_failures,
    )
