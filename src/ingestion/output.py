"""Output contracts for ingestion.

Lower-level ingestion code reports semantic events through this interface
instead of owning stdout or stderr. CLI applications can supply a terminal
renderer, while library callers and tests can use the no-op implementation.
"""

from __future__ import annotations

from typing import Callable, Mapping, Protocol

from src.ingestion.results import CaseRunSummary
from src.ingestion.work_plan import (
    IngestionCaseWork,
    IngestionSessionWork,
    IngestionWorkPlan,
)


class IngestionOutput(Protocol):
    """Receives user-facing ingestion progress and diagnostic events."""

    def run_started(
        self,
        *,
        source: str,
        total_cases: int,
        workers: int,
        work_plan: IngestionWorkPlan | None = None,
        method_identity: Mapping[str, object] | None = None,
    ) -> None: ...

    def worker_status(
        self,
        worker_id: int,
        message: str | Callable[[], str],
    ) -> None: ...

    def deferred_queue_updated(self, deferred: int) -> None: ...

    def case_started(self, *, case_id: str) -> None: ...

    def detail(self, message: str) -> None: ...

    def turn_completed(
        self,
        *,
        case_id: str,
        interaction_id: str,
    ) -> None: ...

    def case_settled(
        self,
        *,
        case_id: str,
        succeeded: bool,
    ) -> None: ...

    def info(self, message: str) -> None: ...

    def warning(self, message: str) -> None: ...

    def error(
        self,
        message: str,
        *,
        exception: BaseException | None = None,
        include_traceback: bool = False,
    ) -> None: ...

    def case_completed(
        self,
        *,
        completed: int,
        total: int,
        case_id: str,
        turns: int,
        display_metrics: Mapping[str, object],
    ) -> None: ...

    def case_failed(
        self,
        *,
        case_id: str,
        error: BaseException,
        fatal: bool = False,
        include_traceback: bool = False,
    ) -> None: ...

    def case_retry(
        self,
        *,
        case_id: str,
        attempt: int,
        max_attempts: int,
        wait_seconds: float,
        worker_id: int | None = None,
        case_index: int | None = None,
        total: int | None = None,
    ) -> None: ...

    def retry_round_completed(
        self,
        *,
        round_number: int,
        initial: bool,
        succeeded: int,
        terminal: int,
        deferred: int,
    ) -> None: ...

    def retry_round_scheduled(
        self,
        *,
        round_number: int,
        deferred: int,
        wait_seconds: float,
        no_progress: bool = False,
    ) -> None: ...

    def run_completed(self, summary: CaseRunSummary) -> None: ...

    def close(self) -> None: ...


class NullIngestionOutput:
    """No-op output for programmatic ingestion and focused unit tests."""

    def run_started(
        self,
        *,
        source: str,
        total_cases: int,
        workers: int,
        work_plan: IngestionWorkPlan | None = None,
        method_identity: Mapping[str, object] | None = None,
    ) -> None:
        return None

    def worker_status(
        self,
        worker_id: int,
        message: str | Callable[[], str],
    ) -> None:
        return None

    def deferred_queue_updated(self, deferred: int) -> None:
        return None

    def case_started(self, *, case_id: str) -> None:
        return None

    def detail(self, message: str) -> None:
        return None

    def turn_completed(
        self,
        *,
        case_id: str,
        interaction_id: str,
    ) -> None:
        return None

    def case_settled(
        self,
        *,
        case_id: str,
        succeeded: bool,
    ) -> None:
        return None

    def info(self, message: str) -> None:
        return None

    def warning(self, message: str) -> None:
        return None

    def error(
        self,
        message: str,
        *,
        exception: BaseException | None = None,
        include_traceback: bool = False,
    ) -> None:
        return None

    def case_completed(
        self,
        *,
        completed: int,
        total: int,
        case_id: str,
        turns: int,
        display_metrics: Mapping[str, object],
    ) -> None:
        return None

    def case_failed(
        self,
        *,
        case_id: str,
        error: BaseException,
        fatal: bool = False,
        include_traceback: bool = False,
    ) -> None:
        return None

    def case_retry(
        self,
        *,
        case_id: str,
        attempt: int,
        max_attempts: int,
        wait_seconds: float,
        worker_id: int | None = None,
        case_index: int | None = None,
        total: int | None = None,
    ) -> None:
        return None

    def retry_round_completed(
        self,
        *,
        round_number: int,
        initial: bool,
        succeeded: int,
        terminal: int,
        deferred: int,
    ) -> None:
        return None

    def retry_round_scheduled(
        self,
        *,
        round_number: int,
        deferred: int,
        wait_seconds: float,
        no_progress: bool = False,
    ) -> None:
        return None

    def run_completed(self, summary: CaseRunSummary) -> None:
        return None

    def close(self) -> None:
        return None
