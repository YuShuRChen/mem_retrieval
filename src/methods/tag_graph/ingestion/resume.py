"""Build TagGraph resume progress from deterministic note identities."""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path

from src.ingestion.contracts import IngestionCaseInput
from src.ingestion.work_plan import IngestionWorkPlan
from src.methods.tag_graph.ingestion.decision_audit import load_source_exclusion_audit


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
    """Seed work from stored notes or exact audited source exclusions."""

    completed_turns = set()
    for case in cases:
        if not case.turns:
            continue
        stored_prefixes = _stored_note_prefixes(
            output_root / case.artifact_name
        )
        if not stored_prefixes and not (
            output_root / case.artifact_name / ".ingestion_audit"
        ).is_dir():
            continue
        found_gap = False
        expected_prefixes = set()
        for index, interaction in enumerate(case.turns, start=1):
            if interaction.occurred_on is None or interaction.ordinal is None:
                raise ValueError(
                    f"TagGraph turn {interaction.turn_id!r} lacks note identity"
                )
            prefix = (
                f"{interaction.occurred_on.isoformat()}-"
                f"{interaction.ordinal:03d}-"
            )
            if prefix in expected_prefixes:
                raise ValueError(
                    f"Duplicate note prefix {prefix!r} in case {case.case_id!r}"
                )
            expected_prefixes.add(prefix)
            excluded_audit = load_source_exclusion_audit(
                case, interaction, output_root / case.artifact_name, prefix
            )
            if prefix in stored_prefixes or excluded_audit is not None:
                if found_gap:
                    raise RuntimeError(
                        "Unsafe non-contiguous resume state for case "
                        f"{case.case_id!r}: stored interaction {index} follows "
                        "an earlier missing note"
                    )
                completed_turns.add(
                    (
                        str(case.case_id),
                        str(interaction.turn_id),
                    )
                )
            else:
                found_gap = True

        unexpected = sorted(stored_prefixes - expected_prefixes)
        if unexpected:
            raise RuntimeError(
                f"Unexpected stored note prefixes for case {case.case_id!r}: "
                f"{unexpected!r}"
            )

    return IngestionWorkPlan.from_cases(
        cases,
        completed_turns=frozenset(completed_turns),
    )
