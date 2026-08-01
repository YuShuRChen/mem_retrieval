"""Build persisted ingestion progress from deterministic note identities."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from datetime import date
from pathlib import Path

from src.evaluations.benchmarking.contracts import BenchmarkCase
from src.evaluations.benchmarking.note_identity import (
    format_note_prefix,
    resolve_note_ordinal,
)
from src.evaluations.ingestion.output import IngestionWorkPlan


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
    cases: Sequence[BenchmarkCase],
    *,
    case_dir_for: Callable[[BenchmarkCase], Path],
) -> IngestionWorkPlan:
    """Return selected work pre-seeded with turns having stored notes."""

    completed_turns = set()
    for case in cases:
        interactions = getattr(case, "interactions", ())
        if not interactions:
            continue
        stored_prefixes = _stored_note_prefixes(case_dir_for(case))
        if not stored_prefixes:
            continue
        day_counters: dict[date, int] = {}
        for interaction in interactions:
            ordinal = resolve_note_ordinal(interaction, day_counters)
            prefix = format_note_prefix(
                interaction.note_date,
                ordinal,
            )
            if prefix in stored_prefixes:
                completed_turns.add(
                    (
                        str(case.case_id),
                        str(interaction.interaction_id),
                    )
                )

    return IngestionWorkPlan.from_cases(
        cases,
        completed_turns=frozenset(completed_turns),
    )
