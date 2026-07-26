"""Shared case-level execution for benchmark ingestion runtimes."""

from __future__ import annotations

import queue
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import (
    Any,
    Callable,
    Generic,
    Mapping,
    Protocol,
    Sequence,
    TypeVar,
)

from src.evaluations.benchmarking.contracts import IngestionCaseResult
from src.evaluations.benchmarking.runtime_contracts import CaseRunSummary
from src.evaluations.ingestion.errors import FatalIngestionRunError
from src.methods.tag_graph.ingestion.circuit_breaker import (
    CooperativeCancellationError,
)


CaseT = TypeVar("CaseT")
RunCase = Callable[[CaseT, int, int, int | None], IngestionCaseResult]
SuccessCallback = Callable[[CaseT, IngestionCaseResult, int, bool], None]
FailureCallback = Callable[[CaseT, Exception, int, bool], None]
FatalClassifier = Callable[[BaseException], bool]


class CancellationState(Protocol):
    @property
    def fatal_event(self) -> threading.Event: ...

    @property
    def root_fatal_error(self) -> BaseException | None: ...

    def set_fatal(self, error: BaseException) -> BaseException: ...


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


@dataclass(frozen=True)
class CaseExecutionFailure(Generic[CaseT]):
    """A nonfatal case failure returned by one execution round.

    ``input_index`` is the one-based position of the case in the sequence
    supplied to this invocation of ``run_cases_concurrently``.
    """

    input_index: int
    case_id: str
    case: CaseT = field(repr=False)
    error: Exception = field(repr=False)


@dataclass(frozen=True)
class ConcurrentRunOutcome(Generic[CaseT]):
    """Results from one case-execution round.

    Successful results and case failures are both ordered by the input
    sequence, regardless of completion order.
    """

    summary: CaseRunSummary
    successful_results: tuple[IngestionCaseResult, ...]
    case_failures: tuple[CaseExecutionFailure[CaseT], ...] = ()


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
    is_fatal_exception: FatalClassifier | None = None,
    cancel_event: threading.Event | None = None,
    cancellation_state: CancellationState | None = None,
    sequential_failure_message: str = "Ingestion aborted due to case failure: {error}",
    concurrent_failure_message: str = "Worker failure: {error}",
) -> ConcurrentRunOutcome:
    """Execute ingestion cases with stable result ordering.

    ``run_case`` receives the case, its one-based input index, the total case
    count, and a worker ID (``None`` in sequential mode). Active benchmark
    runtimes tolerate ordinary case failures and provide a fatal classifier.
    """

    if max_workers < 1:
        raise ValueError("max_workers must be at least one")

    total = len(cases)
    successes: list[tuple[int, IngestionCaseResult]] = []
    failures: list[CaseExecutionFailure[CaseT]] = []
    failed_count = 0
    run_state = cancellation_state or _LocalCancellationState(cancel_event)
    run_cancel_event = run_state.fatal_event

    def abort_for(error: Exception, message: str) -> None:
        root_error = run_state.set_fatal(error)
        raise FatalIngestionRunError(
            message.format(error=root_error)
        ) from root_error

    def effective_error(error: Exception) -> Exception:
        if isinstance(error, CooperativeCancellationError):
            root_error = run_state.root_fatal_error
            if isinstance(root_error, Exception):
                return root_error
        return error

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
        index: int,
        error: Exception,
        completed: int,
        concurrent: bool,
    ) -> None:
        nonlocal failed_count
        failed_count += 1
        case_id = str(getattr(case, "case_id", case))
        failures.append(
            CaseExecutionFailure(
                input_index=index,
                case_id=case_id,
                case=case,
                error=error,
            )
        )
        if on_case_failure is not None:
            on_case_failure(case, error, completed, concurrent)

    if max_workers == 1:
        completed = 0
        for index, case in enumerate(cases, start=1):
            if run_cancel_event.is_set():
                raise CooperativeCancellationError(
                    "Ingestion run cancellation was requested."
                )
            completed += 1
            try:
                result = run_case(case, index, total, None)
            except Exception as error:
                root_error = effective_error(error)
                if not isinstance(error, CooperativeCancellationError):
                    record_failure(case, index, error, completed, False)
                fatal = (
                    is_fatal_exception(root_error)
                    if is_fatal_exception is not None
                    else isinstance(root_error, FatalIngestionRunError)
                )
                if fail_fast or fatal:
                    abort_for(root_error, sequential_failure_message)
            else:
                record_success(case, index, result, completed, False)
    else:
        worker_ids: queue.Queue[int] = queue.Queue()
        for worker_id in range(max_workers):
            worker_ids.put(worker_id)

        def worker(case: CaseT, index: int) -> IngestionCaseResult:
            if run_cancel_event.is_set():
                raise CooperativeCancellationError(
                    "Ingestion run cancellation was requested."
                )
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
                    root_error = effective_error(error)
                    if not isinstance(error, CooperativeCancellationError):
                        record_failure(case, index, error, completed, True)
                    fatal = (
                        is_fatal_exception(root_error)
                        if is_fatal_exception is not None
                        else isinstance(root_error, FatalIngestionRunError)
                    )
                    if fail_fast or fatal:
                        aborting = True
                        stored_root = run_state.set_fatal(root_error)
                        if isinstance(stored_root, Exception):
                            root_error = stored_root
                        for pending in futures:
                            pending.cancel()
                        raise FatalIngestionRunError(
                            concurrent_failure_message.format(
                                error=root_error
                            )
                        ) from root_error
                else:
                    record_success(case, index, result, completed, True)
        finally:
            executor.shutdown(wait=True, cancel_futures=aborting)

    ordered_results = tuple(result for _, result in sorted(successes))
    ordered_failures = tuple(
        sorted(
            failures,
            key=lambda failure: failure.input_index,
        )
    )
    summary = CaseRunSummary(
        total_cases=total,
        succeeded_cases=len(ordered_results),
        failed_cases=failed_count,
        skipped_interactions=sum(result.skipped_count for result in ordered_results),
        processed_interactions=sum(
            result.processed_count for result in ordered_results
        ),
        metrics=metrics,
        failed_case_ids=tuple(
            failure.case_id
            for failure in ordered_failures
        ),
    )
    return ConcurrentRunOutcome(
        summary=summary,
        successful_results=ordered_results,
        case_failures=ordered_failures,
    )
