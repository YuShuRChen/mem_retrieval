"""Test fakes and recording utilities for evaluations tests."""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from src.benchmarks.contracts import (
    BenchmarkCase,
    BenchmarkInteraction,
)
from src.ingestion.contracts import (
    IngestionCaseResult,
    InteractionIngestionResult,
    IngestionProgressSink as IngestionProgressReporter,
)

PENDING = "pending"
RUNNING = "running"
LIVE = "LIVE"
CACHE = "CACHE"
SKIP = "SKIP"
FAILED = "failed"
COMPLETE = "complete"


@dataclass(frozen=True)
class InteractionProgress:
    case_id: str
    interaction_id: str
    index: int
    total: int
    stage_status: Dict[str, str]


@dataclass(frozen=True)
class CaseProgress:
    case_id: str
    status: str
    attempt: int
    completed_interactions: int
    total_interactions: int
    current_interaction: Optional[InteractionProgress] = None


class NullProgressReporter(IngestionProgressReporter):
    """No-op progress reporter for quiet test runs."""

    def case_started(self, case: BenchmarkCase) -> None:
        pass

    def turn_started(self, case: BenchmarkCase, interaction: BenchmarkInteraction, index: int, total: int) -> None:
        pass

    def stage_status(self, interaction_id: str, stage: str, status: str) -> None:
        pass

    def turn_completed(self, result: InteractionIngestionResult) -> None:
        pass

    def case_completed(self, result: IngestionCaseResult) -> None:
        pass


class RecordingProgressReporter(IngestionProgressReporter):
    """Records progress callback events for test assertions."""

    def __init__(self):
        self.events: List[Tuple[str, Any]] = []

    def case_started(self, case: BenchmarkCase) -> None:
        self.events.append(("case_started", case))

    def turn_started(self, case: BenchmarkCase, interaction: BenchmarkInteraction, index: int, total: int) -> None:
        self.events.append(("turn_started", (case, interaction, index, total)))

    def stage_status(self, interaction_id: str, stage: str, status: str) -> None:
        self.events.append(("stage_status", (interaction_id, stage, status)))

    def turn_completed(self, result: InteractionIngestionResult) -> None:
        self.events.append(("turn_completed", result))

    def case_completed(self, result: IngestionCaseResult) -> None:
        self.events.append(("case_completed", result))
