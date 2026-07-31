"""Round-based retry scheduling for failed benchmark ingestion cases."""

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
    """Run failed cases in later rounds until none remain deferred."""

    retry_config = retry_config or DeferredRetryConfig()
    original_total = len(cases)
    pending = [
        _PendingCase(original_index=index, case=case)
        for index, case in enumerate(cases, start=1)
    ]
    successes_by_original_index: dict[int, IngestionCaseResult] = {}
    terminal_failures: list[CaseExecutionFailure[CaseT]] = []
    current_deferred_round = 0
    deferred_rounds_completed = 0
    deferred_case_attempts = 0
    unique_deferred_original_indexes: set[int] = set()

    def run_pending_case(
        pending_case: _PendingCase[CaseT],
        _round_index: int,
        _round_total: int,
        worker_id: int | None,
    ) -> IngestionCaseResult:
        return run_case(
            pending_case.case,
            pending_case.original_index,
            original_total,
            worker_id,
        )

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

    while pending:
        if current_deferred_round > 0:
            deferred_rounds_completed += 1
            deferred_case_attempts += len(pending)

        round_outcome = run_cases_concurrently(
            pending,
            run_case=run_pending_case,
            max_workers=max_workers,
            metrics=metrics,
            on_concurrent_start=on_concurrent_start,
            on_case_success=pending_success_callback,
            on_case_failure=pending_failure_callback,
            fail_fast=fail_fast,
            is_fatal_exception=is_fatal_exception,
            cancel_event=cancel_event,
            cancellation_state=cancellation_state,
            sequential_failure_message=sequential_failure_message,
            concurrent_failure_message=concurrent_failure_message,
        )

        failed_round_indices = {
            failure.input_index
            for failure in round_outcome.case_failures
        }
        successful_result_iter = iter(
            round_outcome.successful_results
        )
        for round_index, pending_case in enumerate(pending, start=1):
            if round_index in failed_round_indices:
                continue
            successes_by_original_index[
                pending_case.original_index
            ] = next(successful_result_iter)

        deferred: list[_PendingCase[CaseT]] = []
        round_terminal = 0
        for failure in round_outcome.case_failures:
            pending_case = failure.case
            disposition = classify_failure(failure.error)
            if disposition is FailureDisposition.DEFER_CASE:
                deferred.append(pending_case)
                unique_deferred_original_indexes.add(
                    pending_case.original_index
                )
                continue
            normalized_failure = CaseExecutionFailure(
                input_index=pending_case.original_index,
                case_id=failure.case_id,
                case=pending_case.case,
                error=failure.error,
            )
            if disposition is FailureDisposition.TERMINAL_CASE:
                terminal_failures.append(normalized_failure)
                round_terminal += 1
                if output is not None:
                    output.case_settled(
                        case_id=failure.case_id,
                        succeeded=False,
                    )
                continue
            if disposition is FailureDisposition.FATAL_RUN:
                raise failure.error
            raise AssertionError(
                "Unsupported failure disposition: "
                f"{disposition!r}"
            )

        round_successes = len(round_outcome.successful_results)
        initial_round = current_deferred_round == 0
        if output is not None:
            output.retry_round_completed(
                round_number=current_deferred_round,
                initial=initial_round,
                succeeded=round_successes,
                terminal=round_terminal,
                deferred=len(deferred),
            )
        elif log_fn is not None and initial_round:
            log_fn(
                "[INITIAL ROUND COMPLETE] "
                f"{round_successes} succeeded, "
                f"{round_terminal} terminal, "
                f"{len(deferred)} deferred."
            )
        elif log_fn is not None:
            log_fn(
                f"[DEFERRED ROUND {current_deferred_round} COMPLETE] "
                f"{round_successes} succeeded, "
                f"{round_terminal} terminal, "
                f"{len(deferred)} still deferred."
            )

        if not deferred:
            break

        next_deferred_round = current_deferred_round + 1
        wait_seconds = retry_config.wait_seconds_for_round(
            next_deferred_round
        )
        no_progress = round_successes == 0 and round_terminal == 0
        if output is not None:
            output.retry_round_scheduled(
                round_number=next_deferred_round,
                deferred=len(deferred),
                wait_seconds=wait_seconds,
                no_progress=no_progress,
            )
        elif log_fn is not None and no_progress:
            round_label = (
                "INITIAL ROUND"
                if current_deferred_round == 0
                else f"DEFERRED ROUND {current_deferred_round}"
            )
            log_fn(
                f"[{round_label}] No cases completed; "
                "all failed cases will be retried after cooldown."
            )
        if output is None and log_fn is not None:
            log_fn(
                f"[DEFERRED ROUND {next_deferred_round}] "
                f"Retrying {len(deferred)} case(s) "
                f"after {wait_seconds:g} seconds."
            )
        sleep_fn(wait_seconds)
        pending = deferred
        current_deferred_round = next_deferred_round

    ordered_successes = tuple(
        result
        for _, result in sorted(
            successes_by_original_index.items()
        )
    )
    ordered_terminal_failures = tuple(
        sorted(
            terminal_failures,
            key=lambda failure: failure.input_index,
        )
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
