"""Filesystem-backed TagGraph ingestion store."""

from datetime import date
from pathlib import Path
from typing import List

from src.methods.tag_graph.graph import TagGraph
from src.methods.tag_graph.ingestion.runtime_protocols import TagGraphStore
from src.ingestion.output import (
    IngestionOutput,
    NullIngestionOutput,
)


def find_existing_note(case_dir: Path, prefix: str) -> Path | None:
    """Find the first stored note matching a deterministic identity prefix."""
    if not case_dir.exists():
        return None

    matches = [
        file_path
        for file_path in case_dir.glob(f"{prefix}*.md")
        if file_path.name != "ontology.md" and file_path.is_file()
    ]
    return min(matches, key=lambda path: path.name) if matches else None


class FileTagGraphStore(TagGraphStore):
    """Evaluation-owned wrapper connecting generic ingestion to TagGraph storage."""

    def __init__(
        self,
        case_dir: Path,
        *,
        output: IngestionOutput | None = None,
    ):
        self.case_dir = case_dir
        self.output = output or NullIngestionOutput()
        # Initialize TagGraph (no LLM required for write/remember operations)
        self.tg = TagGraph(
            storage_dir=case_dir,
            llm=None,
            info_fn=self.output.detail,
            warning_fn=self.output.warning,
        )
        
        # 5. Refresh engine when an ontology already exists
        if (case_dir / "ontology.md").exists():
            self.tg._refresh_engine()

    def current_tags(self) -> List[str]:
        """Fetch all currently stored tags from the ontology."""
        return self.tg.engine.ontology.get_all_tags()

    def remember_turn(
        self,
        *,
        conversation_text: str,
        response_json: str,
        note_date: date,
        note_ordinal: int | None = None,
    ) -> Path | None:
        """Store the processed turn note and retrieve the newly created note path."""
        # 24. Record files matching *.md before writing
        before_files = {
            p for p in self.case_dir.glob("*.md")
            if p.is_file() and p.name != "ontology.md"
        }
        
        self.tg.remember({
            "prompt": conversation_text,
            "response": response_json,
            "file_date": note_date,
            "note_ordinal": note_ordinal,
        })
        
        # Record files matching *.md after writing
        after_files = {
            p for p in self.case_dir.glob("*.md")
            if p.is_file() and p.name != "ontology.md"
        }
        
        new_files = after_files - before_files
        if new_files:
            return sorted(list(new_files), key=lambda p: p.name)[0]
            
        return None
