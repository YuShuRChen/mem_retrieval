"""Shared case-level execution for benchmark ingestion runtimes."""

from __future__ import annotations

import queue
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence, TypeVar

from src.evaluations.benchmarking.contracts import IngestionCaseResult
from src.evaluations.benchmarking.runtime_contracts import CaseRunSummary
from src.evaluations.ingestion.errors import FatalIngestionRunError


CaseT = TypeVar("CaseT")
RunCase = Callable[[CaseT, int, int, int | None], IngestionCaseResult]
SuccessCallback = Callable[[CaseT, IngestionCaseResult, int, bool], None]
FailureCallback = Callable[[CaseT, Exception, int, bool], None]


@dataclass(frozen=True)
class ConcurrentRunOutcome:
    """Summary and input-ordered successful results from a case run."""

    summary: CaseRunSummary
    successful_results: tuple[IngestionCaseResult, ...]


def run_cases_concurrently(
    cases: Sequence[CaseT],
    *,
    run_case: RunCase[CaseT],
    max_workers: int,
    metrics: Mapping[str, Any],
    on_concurrent_start: Callable[[], None] | None = None,
    on_case_success: SuccessCallback[CaseT] | None = None,
    on_case_failure: FailureCallback[CaseT] | None = None,
    fail_fast: bool = True,
    sequential_failure_message: str = "Ingestion aborted due to case failure: {error}",
    concurrent_failure_message: str = "Worker failure: {error}",
) -> ConcurrentRunOutcome:
    """Execute ingestion cases with stable result ordering.

    ``run_case`` receives the case, its one-based input index, the total case
    count, and a worker ID (``None`` in sequential mode). Active benchmark
    runtimes use the behavior-preserving ``fail_fast=True`` policy.
    """

    if max_workers < 1:
        raise ValueError("max_workers must be at least one")

    total = len(cases)
    successes: list[tuple[int, IngestionCaseResult]] = []
    failed_count = 0

    def record_success(
        case: CaseT,
        index: int,
        result: IngestionCaseResult,
        completed: int,
        concurrent: bool,
    ) -> None:
        successes.append((index, result))
        if on_case_success is not None:
            on_case_success(case, result, completed, concurrent)

    def record_failure(
        case: CaseT,
        error: Exception,
        completed: int,
        concurrent: bool,
    ) -> None:
        nonlocal failed_count
        failed_count += 1
        if on_case_failure is not None:
            on_case_failure(case, error, completed, concurrent)

    if max_workers == 1:
        completed = 0
        for index, case in enumerate(cases, start=1):
            completed += 1
            try:
                result = run_case(case, index, total, None)
            except Exception as error:
                record_failure(case, error, completed, False)
                if fail_fast or isinstance(error, FatalIngestionRunError):
                    raise FatalIngestionRunError(
                        sequential_failure_message.format(error=error)
                    ) from error
            else:
                record_success(case, index, result, completed, False)
    else:
        worker_ids: queue.Queue[int] = queue.Queue()
        for worker_id in range(max_workers):
            worker_ids.put(worker_id)

        def worker(case: CaseT, index: int) -> IngestionCaseResult:
            worker_id = worker_ids.get()
            try:
                return run_case(case, index, total, worker_id)
            finally:
                worker_ids.put(worker_id)

        if on_concurrent_start is not None:
            on_concurrent_start()

        executor = ThreadPoolExecutor(max_workers=max_workers)
        futures = {
            executor.submit(worker, case, index): (index, case)
            for index, case in enumerate(cases, start=1)
        }
        completed = 0
        aborting = False
        try:
            for future in as_completed(futures):
                index, case = futures[future]
                completed += 1
                try:
                    result = future.result()
                except Exception as error:
                    record_failure(case, error, completed, True)
                    if fail_fast or isinstance(error, FatalIngestionRunError):
                        aborting = True
                        for pending in futures:
                            pending.cancel()
                        raise FatalIngestionRunError(
                            concurrent_failure_message.format(error=error)
                        ) from error
                else:
                    record_success(case, index, result, completed, True)
        finally:
            executor.shutdown(wait=True, cancel_futures=aborting)

    ordered_results = tuple(result for _, result in sorted(successes))
    summary = CaseRunSummary(
        total_cases=total,
        succeeded_cases=len(ordered_results),
        failed_cases=failed_count,
        skipped_interactions=sum(result.skipped_count for result in ordered_results),
        processed_interactions=sum(
            result.processed_count for result in ordered_results
        ),
        metrics=metrics,
    )
    return ConcurrentRunOutcome(
        summary=summary,
        successful_results=ordered_results,
    )
