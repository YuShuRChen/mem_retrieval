from datetime import date
from pathlib import Path
from typing import Any, List, Mapping, Protocol, runtime_checkable

from src.methods.tag_graph.ingestion.contracts import TurnInput, TurnIngestionResult
from src.evaluations.benchmarking.contracts import (
    BenchmarkCase,
    BenchmarkInteraction,
    InteractionIngestionResult,
    IngestionCaseResult,
)


@runtime_checkable
class TurnPipeline(Protocol):
    def process_turn(
        self,
        *,
        turn: TurnInput,
        current_tags: List[str],
        context_log: str = "",
        status_callback=None,
    ) -> TurnIngestionResult:
        """Processes one dialogue turn through the four-pass pipeline."""
        ...


@runtime_checkable
class CasePipelineFactory(Protocol):
    def __call__(
        self,
        *,
        case_dir: Path,
        log_fn,
    ) -> TurnPipeline:
        """Factory callable that returns a TurnPipeline for a given case directory."""
        ...


@runtime_checkable
class TagGraphStore(Protocol):
    def current_tags(self) -> List[str]:
        """Fetch the list of currently existing ontology tags in the store."""
        ...

    def remember_turn(
        self,
        *,
        conversation_text: str,
        response_json: str,
        note_date: date,
        note_ordinal: int | None = None,
    ) -> Path | None:
        """Store the processed turn note and ontology updates in the database."""
        ...


@runtime_checkable
class TagGraphStoreFactory(Protocol):
    def __call__(self, case_dir: Path) -> TagGraphStore:
        """Factory callable that returns a TagGraphStore for a given case directory."""
        ...


@runtime_checkable
class IngestionProgressReporter(Protocol):
    def case_started(self, case: BenchmarkCase) -> None:
        """Event triggered when case ingestion starts."""
        ...

    def interaction_started(
        self,
        case: BenchmarkCase,
        interaction: BenchmarkInteraction,
        index: int,
        total: int,
    ) -> None:
        """Event triggered before processing a single interaction."""
        ...

    def stage_status(
        self,
        interaction_id: str,
        stage: str,
        status: str,
    ) -> None:
        """Event triggered when a pipeline stage status updates."""
        ...

    def stage_attempt(
        self,
        interaction_id: str,
        stage: str,
        attempt_kind: str,
        current: int,
        maximum: int,
    ) -> None:
        """Event triggered when a provider or validation attempt changes."""
        ...

    def interaction_completed(
        self,
        result: InteractionIngestionResult,
    ) -> None:
        """Event triggered when interaction ingestion completes or skips."""
        ...

    def case_completed(
        self,
        result: IngestionCaseResult,
    ) -> None:
        """Event triggered when case ingestion finishes successfully."""
        ...
