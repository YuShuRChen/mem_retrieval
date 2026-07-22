from datetime import date
from pathlib import Path
from typing import MutableMapping

from .contracts import BenchmarkInteraction


def format_note_prefix(
    note_date: date,
    ordinal: int,
) -> str:
    """Format the note prefix matching YYYY-MM-DD-NNN-."""
    if ordinal <= 0:
        raise ValueError("Ordinal must be positive")
    return f"{note_date.isoformat()}-{ordinal:03d}-"


def find_existing_note(
    case_dir: Path,
    prefix: str,
) -> Path | None:
    """Search for an existing note matching the prefix (excluding ontology.md)."""
    if not case_dir.exists():
        return None
        
    matches = []
    for file_path in case_dir.glob(f"{prefix}*.md"):
        if file_path.name != "ontology.md" and file_path.is_file():
            matches.append(file_path)
            
    if not matches:
        return None
        
    # Return first match deterministically (sorted by name)
    matches.sort(key=lambda p: p.name)
    return matches[0]


def resolve_note_ordinal(
    interaction: BenchmarkInteraction,
    counters: MutableMapping[date, int],
) -> int:
    """Resolve the ordinal sequence number for the interaction note."""
    note_date = interaction.note_date
    
    if interaction.note_ordinal is not None:
        val = interaction.note_ordinal
        if val <= 0:
            raise ValueError("note_ordinal must be positive")
            
        prev = counters.get(note_date, 0)
        if val <= prev:
            raise ValueError(
                f"note_ordinal {val} must be strictly greater than "
                f"previously consumed ordinal {prev} for date {note_date}"
            )
        counters[note_date] = val
        return val
    else:
        val = counters.get(note_date, 0) + 1
        counters[note_date] = val
        return val
