"""Internal protocols for the TagGraph ingestion runtime."""

from datetime import date
from pathlib import Path
from typing import List, Protocol, runtime_checkable

from src.methods.tag_graph.ingestion.contracts import TurnInput, TurnIngestionResult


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
