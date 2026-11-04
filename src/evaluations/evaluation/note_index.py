import re
from dataclasses import dataclass
from datetime import date
from typing import Mapping, Optional

from src.benchmarks.contracts import BenchmarkCase, BenchmarkInteraction
from src.benchmarks.note_identity import format_note_prefix, resolve_note_ordinal
from src.ingestion.source_artifacts import validate_source_exclusion


@dataclass(frozen=True)
class NoteSourceEntry:
    prefix: str
    interaction_id: str
    source_id: str
    session_id: str | None
    note_date: date
    note_ordinal: int


@dataclass(frozen=True)
class NoteSourceIndex:
    entries: tuple[NoteSourceEntry, ...]
    by_prefix: Mapping[str, NoteSourceEntry]

    def resolve_filename(
        self,
        filename: str,
    ) -> Optional[NoteSourceEntry]:
        """Resolves a filename in case_dir to its canonical NoteSourceEntry using its prefix."""
        name_lower = filename.lower()
        if (
            name_lower == "ontology.md"
            or name_lower.startswith("readme")
            or name_lower in {"manifest.md", "ingestion_manifest.md"}
            or filename.startswith(".")
            or not filename.endswith(".md")
        ):
            return None

        # Extract prefix matching YYYY-MM-DD-NNN-
        match = re.match(r"^(\d{4}-\d{2}-\d{2}-\d{3}-)", filename)
        if match:
            prefix = match.group(1)
            return self.by_prefix.get(prefix)
        return None


def interaction_expects_note(interaction: BenchmarkInteraction) -> bool:
    """Return whether an audited source interaction should emit a note.

    Adapter-declared source exclusions are successful no-note outcomes, not
    incomplete ingestion.  Validate the durable record before allowing it to
    reduce the expected note count so malformed metadata cannot hide a missing
    note.
    """

    exclusion = interaction.metadata.get("source_exclusion")
    if exclusion is None:
        return True
    validate_source_exclusion(exclusion)
    messages = []
    if interaction.user_text:
        messages.append({"role": "user", "content": interaction.user_text})
    if interaction.assistant_text:
        messages.append(
            {"role": "assistant", "content": interaction.assistant_text}
        )
    if (
        exclusion["messages"] != messages
        or exclusion["source_message_indices"]
        != list(interaction.metadata.get("source_message_indices", ()))
        or interaction.metadata.get("has_answer")
    ):
        raise ValueError(
            "Source exclusion does not match the benchmark interaction"
        )
    return False


def expected_note_count(case: BenchmarkCase) -> int:
    """Count interactions whose audited outcome requires a stored note."""

    return sum(interaction_expects_note(item) for item in case.interactions)


def build_note_source_index(
    case: BenchmarkCase,
    note_identity_version: Optional[str] = None,
) -> NoteSourceIndex:
    """Builds a NoteSourceIndex from a canonical BenchmarkCase."""
    if case.benchmark == "longmemeval" and note_identity_version is not None:
        adapter_version = next(
            (
                inter.metadata.get("message_normalization_version")
                for inter in case.interactions
                if inter.metadata.get("message_normalization_version")
            ),
            None,
        )
        if adapter_version is not None and adapter_version != note_identity_version:
            raise ValueError(
                "LongMemEval adapter/corpus identity mismatch: "
                f"adapter={adapter_version!r}, corpus={note_identity_version!r}. "
                "Use a freshly ingested role-aware corpus."
            )
    counters = {}
    entries = []
    seen_prefixes = set()
    seen_interaction_ids = set()

    for inter in case.interactions:
        if note_identity_version == "compact_v0":
            # For compact_v0, we ignore note_ordinal and number sequentially
            ordinal = counters.get(inter.note_date, 0) + 1
            counters[inter.note_date] = ordinal
        else:
            # For reserved_slots_v1, we resolve using note_ordinal
            ordinal = resolve_note_ordinal(inter, counters)
        prefix = format_note_prefix(inter.note_date, ordinal)

        # Collision check
        if prefix in seen_prefixes:
            raise ValueError(f"Prefix collision detected: {prefix}")
        if inter.interaction_id in seen_interaction_ids:
            raise ValueError(f"Duplicate interaction ID detected: {inter.interaction_id}")

        seen_prefixes.add(prefix)
        seen_interaction_ids.add(inter.interaction_id)

        entry = NoteSourceEntry(
            prefix=prefix,
            interaction_id=inter.interaction_id,
            source_id=inter.source_id,
            session_id=inter.session_id,
            note_date=inter.note_date,
            note_ordinal=ordinal
        )
        entries.append(entry)

    by_prefix = {entry.prefix: entry for entry in entries}
    return NoteSourceIndex(entries=tuple(entries), by_prefix=by_prefix)
