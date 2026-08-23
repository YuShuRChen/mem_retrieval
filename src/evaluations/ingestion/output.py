"""Output contracts for benchmark ingestion.

Lower-level ingestion code reports semantic events through this interface
instead of owning stdout or stderr. CLI applications can supply a terminal
renderer, while library callers and tests can use the no-op implementation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol, Sequence

from src.evaluations.benchmarking.contracts import BenchmarkCase
from src.evaluations.benchmarking.runtime_contracts import CaseRunSummary


@dataclass(frozen=True)
class IngestionSessionWork:
    """The interaction identities belonging to one benchmark session."""

    interaction_ids: tuple[str, ...]


@dataclass(frozen=True)
class IngestionCaseWork:
    """The sessions and interactions belonging to one selected case."""

    case_id: str
    sessions: tuple[IngestionSessionWork, ...]

    @property
    def interaction_ids(self) -> tuple[str, ...]:
        return tuple(
            interaction_id
            for session in self.sessions
            for interaction_id in session.interaction_ids
        )


@dataclass(frozen=True)
class IngestionWorkPlan:
    """Selected hierarchical work used for exact progress accounting."""

    cases: tuple[IngestionCaseWork, ...]
    completed_turns: frozenset[tuple[str, str]] = frozenset()

    @classmethod
    def from_cases(
        cls,
        cases: Sequence[BenchmarkCase],
        *,
        completed_turns: frozenset[tuple[str, str]] = frozenset(),
    ) -> "IngestionWorkPlan":
        case_work = []
        for case_index, case in enumerate(cases, start=1):
            session_order = []
            session_interactions: dict[object, list[str]] = {}
            for interaction in getattr(case, "interactions", ()):
                session_id = interaction.session_id
                if session_id not in session_interactions:
                    session_order.append(session_id)
                    session_interactions[session_id] = []
                session_interactions[session_id].append(
                    interaction.interaction_id
                )
            case_work.append(IngestionCaseWork(
                case_id=str(getattr(case, "case_id", case_index)),
                sessions=tuple(
                    IngestionSessionWork(
                        interaction_ids=tuple(
                            session_interactions[session_id]
                        )
                    )
                    for session_id in session_order
                ),
            ))
        return cls(
            cases=tuple(case_work),
            completed_turns=completed_turns,
        )

    @property
    def total_sessions(self) -> int:
        return sum(len(case.sessions) for case in self.cases)

    @property
    def total_turns(self) -> int:
        return sum(
            len(case.interaction_ids)
            for case in self.cases
        )


class IngestionOutput(Protocol):
    """Receives user-facing ingestion progress and diagnostic events."""

    def run_started(
        self,
        *,
        benchmark: str,
        total_cases: int,
        workers: int,
        work_plan: IngestionWorkPlan | None = None,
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
        tags: int,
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
        benchmark: str,
        total_cases: int,
        workers: int,
        work_plan: IngestionWorkPlan | None = None,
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
        tags: int,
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
