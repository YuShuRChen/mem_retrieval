"""Method-agnostic progress reporting for ingestion."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Tuple

from src.ingestion.contracts import (
    IngestionCaseInput,
    IngestionCaseResult,
    IngestionProgressSink,
    IngestionTurnInput,
    InteractionIngestionResult,
)
from src.ingestion.output import IngestionOutput, NullIngestionOutput


@dataclass(frozen=True)
class StageDescriptor:
    """Descriptor for a pipeline stage."""

    name: str
    display_name: str
    position: int
    total: int


class StandardIngestionProgressReporter(IngestionProgressSink):
    """Generic progress reporter tracking ingestion across cases, sessions, and interactions."""

    def __init__(
        self,
        case_idx: Optional[int] = None,
        total_cases: Optional[int] = None,
        worker_id: Optional[int] = None,
        log_fn: Callable[[str], None] = print,
        output: IngestionOutput | None = None,
        case: Optional[IngestionCaseInput] = None,
    ):
        self.case_idx = case_idx
        self.total_cases = total_cases
        self.worker_id = worker_id
        self.log_fn = log_fn
        self.output = output or NullIngestionOutput()

        self.case: Optional[IngestionCaseInput] = None
        self.case_id: str = ""
        self.sessions: Tuple[str, ...] = ()
        self.total_sessions: int = 0
        self.total_interactions: int = 0
        self.processed_count: int = 0
        self.skipped_count: int = 0
        self.failed_count: int = 0

        if case is not None:
            self._init_case(case)

    def _init_case(self, case: IngestionCaseInput) -> None:
        self.case = case
        self.case_id = case.case_id
        self.sessions = tuple(
            dict.fromkeys(
                interaction.session_id
                for interaction in case.turns
            )
        )
        self.total_sessions = len(self.sessions)
        self.total_interactions = len(case.turns)

    def _update_status(self, status_msg: str) -> None:
        if self.worker_id is not None:
            prefix = (
                f"[{self.case_idx}/{self.total_cases}] Case {self.case_id}"
                if (self.case_idx is not None and self.total_cases is not None)
                else f"Case {self.case_id}"
            )
            self.output.worker_status(self.worker_id, f"{prefix} - {status_msg}")

    def case_started(self, case: IngestionCaseInput) -> None:
        self._init_case(case)
        self.output.case_started(case_id=case.case_id)

        header = (
            f"\n--- Case {self.case_idx}/{self.total_cases}: {case.case_id} ---"
            if (self.case_idx is not None and self.total_cases is not None)
            else f"\n--- Case: {case.case_id} ---"
        )
        self.log_fn(header)
        self._update_status("Starting...")

    def turn_started(
        self,
        case: IngestionCaseInput,
        interaction: IngestionTurnInput,
        index: int,
        total: int,
    ) -> None:
        session_id = interaction.session_id
        session_idx = (
            self.sessions.index(session_id) + 1
            if session_id in self.sessions
            else 1
        )
        self.log_fn(
            f"  Interaction [{index + 1}/{total}] {interaction.turn_id} "
            f"(Session {session_idx}/{self.total_sessions}: {session_id})"
        )
        self._update_status(f"Interaction {index + 1}/{total}")

    def stage_status(
        self,
        interaction_id: str,
        stage: str,
        status: str,
    ) -> None:
        self.log_fn(f"    Stage {stage}: {status}")

    def stage_attempt(
        self,
        interaction_id: str,
        stage: str,
        status: str,
        current: int,
        maximum: int,
    ) -> None:
        self.log_fn(
            f"    Stage {stage}: attempt {current}/{maximum} ({status})"
        )

    def turn_completed(
        self,
        result: InteractionIngestionResult,
    ) -> None:
        if result.skipped_existing:
            self.skipped_count += 1
            self.log_fn(
                f"    Interaction {result.interaction_id}: skipped (cached/existing)"
            )
        else:
            self.processed_count += 1
            self.log_fn(f"    Interaction {result.interaction_id}: completed")
        self.output.turn_completed(
            case_id=self.case_id,
            interaction_id=result.interaction_id,
        )

    def case_completed(
        self,
        result: IngestionCaseResult,
    ) -> None:
        self.log_fn(
            f"--- Case {result.case_id} completed: {result.processed_count} processed, {result.skipped_count} skipped ---"
        )
        self._update_status("Completed")
