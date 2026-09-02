"""Neutral work-plan structures used for ingestion progress accounting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Sequence

if TYPE_CHECKING:
    from src.ingestion.contracts import IngestionCaseInput


@dataclass(frozen=True)
class IngestionSessionWork:
    turn_ids: tuple[str, ...]


@dataclass(frozen=True)
class IngestionCaseWork:
    case_id: str
    sessions: tuple[IngestionSessionWork, ...]


@dataclass(frozen=True)
class IngestionWorkPlan:
    cases: tuple[IngestionCaseWork, ...]
    completed_turns: frozenset[tuple[str, str]] = frozenset()

    @classmethod
    def from_cases(
        cls,
        cases: Sequence["IngestionCaseInput"],
        *,
        completed_turns: frozenset[tuple[str, str]] = frozenset(),
    ) -> "IngestionWorkPlan":
        case_work: list[IngestionCaseWork] = []
        for case in cases:
            session_order: list[str | None] = []
            session_turns: dict[str | None, list[str]] = {}
            for turn in case.turns:
                session_id = turn.session_id
                if session_id not in session_turns:
                    session_order.append(session_id)
                    session_turns[session_id] = []
                session_turns[session_id].append(str(turn.turn_id))
            case_work.append(
                IngestionCaseWork(
                    case_id=str(case.case_id),
                    sessions=tuple(
                        IngestionSessionWork(
                            turn_ids=tuple(session_turns[session_id])
                        )
                        for session_id in session_order
                    ),
                )
            )
        return cls(tuple(case_work), completed_turns)

    @property
    def total_sessions(self) -> int:
        return sum(len(case.sessions) for case in self.cases)

    @property
    def total_turns(self) -> int:
        return sum(
            len(session.turn_ids)
            for case in self.cases
            for session in case.sessions
        )
