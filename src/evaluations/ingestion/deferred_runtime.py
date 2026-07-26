"""Round-based retry scheduling for failed benchmark ingestion cases."""

from __future__ import annotations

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


@dataclass(frozen=True)
class DeferredRetryConfig:
    initial_wait_seconds: float = 120.0
    backoff_multiplier: float = 2.0
    max_wait_seconds: float = 600.0

    def __post_init__(self) -> None:
        if self.initial_wait_seconds < 0:
            raise ValueError(
                "initial_wait_seconds must be non-negative"
            )
        if self.backoff_multiplier < 1:
            raise ValueError(
                "backoff_multiplier must be at least one"
            )
        if self.max_wait_seconds < 0:
            raise ValueError(
                "max_wait_seconds must be non-negative"
            )
        if self.max_wait_seconds < self.initial_wait_seconds:
            raise ValueError(
                "max_wait_seconds must be at least initial_wait_seconds"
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
    log_fn: Callable[[str], None] = print,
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
    deferred_round = 0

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
        for failure in round_outcome.case_failures:
            pending_case = failure.case
            disposition = classify_failure(failure.error)
            if disposition is FailureDisposition.DEFER_CASE:
                deferred.append(pending_case)
                continue
            normalized_failure = CaseExecutionFailure(
                input_index=pending_case.original_index,
                case_id=failure.case_id,
                case=pending_case.case,
                error=failure.error,
            )
            if disposition is FailureDisposition.TERMINAL_CASE:
                terminal_failures.append(normalized_failure)
                continue
            if disposition is FailureDisposition.FATAL_RUN:
                raise failure.error
            raise AssertionError(
                "Unsupported failure disposition: "
                f"{disposition!r}"
            )

        if not deferred:
            break

        deferred_round += 1
        wait_seconds = retry_config.wait_seconds_for_round(
            deferred_round
        )
        if len(deferred) == len(pending):
            log_fn(
                f"[DEFERRED ROUND {deferred_round}] "
                "No cases completed in the previous round; "
                "continuing after cooldown."
            )
        log_fn(
            f"[DEFERRED ROUND {deferred_round}] "
            f"Retrying {len(deferred)} failed case(s) "
            f"after {wait_seconds:g} seconds."
        )
        sleep_fn(wait_seconds)
        pending = deferred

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
        metrics=metrics,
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
