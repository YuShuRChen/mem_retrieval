"""Build TagGraph resume progress from deterministic note identities."""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path

from src.ingestion.contracts import IngestionCaseInput
from src.ingestion.work_plan import IngestionWorkPlan


NOTE_PREFIX_PATTERN = re.compile(
    r"^(?P<prefix>\d{4}-\d{2}-\d{2}-\d{3}-)"
)


def _stored_note_prefixes(case_dir: Path) -> frozenset[str]:
    prefixes = set()
    if not case_dir.exists():
        return frozenset()
    for note_path in case_dir.glob("*.md"):
        if not note_path.is_file() or note_path.name == "ontology.md":
            continue
        match = NOTE_PREFIX_PATTERN.match(note_path.name)
        if match is not None:
            prefixes.add(match.group("prefix"))
    return frozenset(prefixes)


def build_resumable_work_plan(
    cases: Sequence[IngestionCaseInput],
    *,
    output_root: Path,
) -> IngestionWorkPlan:
    """Return selected work pre-seeded with turns having stored notes."""

    completed_turns = set()
    for case in cases:
        if not case.turns:
            continue
        stored_prefixes = _stored_note_prefixes(
            output_root / case.artifact_name
        )
        if not stored_prefixes:
            continue
        for interaction in case.turns:
            if interaction.occurred_on is None or interaction.ordinal is None:
                continue
            prefix = (
                f"{interaction.occurred_on.isoformat()}-"
                f"{interaction.ordinal:03d}-"
            )
            if prefix in stored_prefixes:
                completed_turns.add(
                    (
                        str(case.case_id),
                        str(interaction.turn_id),
                    )
                )

    return IngestionWorkPlan.from_cases(
        cases,
        completed_turns=frozenset(completed_turns),
    )
