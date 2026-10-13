"""Map LongMemEval notes to source sessions for filter evaluation.

Historical positional-v6 and corrected role-aware corpora use different note
identities. The selected manifest identity determines the matching index.
"""

import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

from src.benchmarks.longmemeval import (
    LONGMEMEVAL_MESSAGE_NORMALIZATION_VERSION,
    LongMemEvalAdapter,
)
from src.evaluations.evaluation.note_index import build_note_source_index
from src.methods.tag_graph.canonical import TAG_PATTERN
from src.methods.tag_graph.retrieval.filtering import SessionFeatures, filter_tokens


_NOTE_PREFIX = re.compile(r"^(\d{4}-\d{2}-\d{2}-\d{3}-)")
_DATE_FORMAT = "%Y/%m/%d (%a) %H:%M"
HISTORICAL_LONGMEMEVAL_NOTE_IDENTITY = "reserved_slots_v1"
SUPPORTED_LONGMEMEVAL_NOTE_IDENTITIES = frozenset(
    {
        HISTORICAL_LONGMEMEVAL_NOTE_IDENTITY,
        LONGMEMEVAL_MESSAGE_NORMALIZATION_VERSION,
    }
)


@dataclass(frozen=True)
class EvaluationCorpusIdentity:
    pipeline_version: str
    note_identity_version: str
    model: str

    def as_dict(self) -> dict[str, str]:
        return {
            "pipeline_version": self.pipeline_version,
            "note_identity_version": self.note_identity_version,
            "model": self.model,
        }


def validate_evaluation_manifest(
    manifest: Mapping[str, Any],
    *,
    case_id: str,
    expected_model: str | None,
    expected_note_identity_version: str | None,
    observed_identity: EvaluationCorpusIdentity | None,
) -> EvaluationCorpusIdentity:
    """Validate one case and reject mixed-model or mixed-identity corpora."""

    identity = EvaluationCorpusIdentity(
        pipeline_version=str(manifest.get("pipeline_version") or ""),
        note_identity_version=str(
            manifest.get("note_identity_version") or ""
        ),
        model=str(manifest.get("model") or ""),
    )
    if identity.pipeline_version != "four_pass_hierarchical_v6":
        raise ValueError(
            f"Case {case_id} has unsupported pipeline version "
            f"{identity.pipeline_version!r}"
        )
    if identity.note_identity_version not in SUPPORTED_LONGMEMEVAL_NOTE_IDENTITIES:
        raise ValueError(
            f"Case {case_id} has unsupported LongMemEval note identity "
            f"{identity.note_identity_version!r}"
        )
    if expected_model is not None and identity.model != expected_model:
        raise ValueError(
            f"Case {case_id} model {identity.model!r} does not match "
            f"expected model {expected_model!r}"
        )
    if (
        expected_note_identity_version is not None
        and identity.note_identity_version != expected_note_identity_version
    ):
        raise ValueError(
            f"Case {case_id} note identity {identity.note_identity_version!r} "
            f"does not match expected identity "
            f"{expected_note_identity_version!r}"
        )
    if observed_identity is not None and identity != observed_identity:
        raise ValueError(
            "Mixed evaluation corpus identities: "
            f"first={observed_identity.as_dict()!r}, "
            f"case {case_id}={identity.as_dict()!r}"
        )
    return identity


def _normalized(text: str) -> str:
    return "".join(char for char in text if unicodedata.category(char) != "Cf").strip()


def cases_with_skipped_user_messages(records: list[Mapping[str, Any]]) -> tuple[str, ...]:
    """Identify cases where the positional v6 adapter lost substantive users."""
    affected = []
    for record in records:
        skipped = any(
            first.get("role") == "assistant"
            and second.get("role") == "user"
            and not _normalized(first.get("content") or "")
            and bool(_normalized(second.get("content") or ""))
            for session in record["haystack_sessions"]
            for first, second in zip(session[::2], session[1::2])
        )
        if skipped:
            affected.append(str(record["question_id"]))
    return tuple(sorted(affected))


def v6_note_session_index(record: Mapping[str, Any]) -> dict[str, str]:
    """Return v6 filename-prefix to source session ID for one benchmark case."""
    sessions = list(zip(
        record["haystack_session_ids"],
        record["haystack_dates"],
        record["haystack_sessions"],
    ))
    ordered = sorted(
        enumerate(sessions),
        key=lambda item: (datetime.strptime(item[1][1], _DATE_FORMAT), item[0]),
    )
    day_ordinals: dict[str, int] = defaultdict(int)
    prefixes = {}
    for _, (session_id, raw_date, messages) in ordered:
        day = datetime.strptime(raw_date, _DATE_FORMAT).date().isoformat()
        for message in messages[::2]:
            if not _normalized(message.get("content") or ""):
                continue
            day_ordinals[day] += 1
            prefix = f"{day}-{day_ordinals[day]:03d}-"
            prefixes[prefix] = str(session_id)
    return prefixes


def role_aware_note_session_index(
    record: Mapping[str, Any],
) -> dict[str, str]:
    """Use the production role-aware adapter to reconstruct note prefixes."""

    case = LongMemEvalAdapter()._parse_records([dict(record)])[0]
    index = build_note_source_index(
        case,
        note_identity_version=LONGMEMEVAL_MESSAGE_NORMALIZATION_VERSION,
    )
    return {
        entry.prefix: str(entry.session_id)
        for entry in index.entries
        if entry.session_id is not None
    }


def note_session_index(
    record: Mapping[str, Any],
    *,
    note_identity_version: str,
) -> dict[str, str]:
    if note_identity_version == HISTORICAL_LONGMEMEVAL_NOTE_IDENTITY:
        return v6_note_session_index(record)
    if note_identity_version == LONGMEMEVAL_MESSAGE_NORMALIZATION_VERSION:
        return role_aware_note_session_index(record)
    raise ValueError(
        f"Unsupported LongMemEval note identity: {note_identity_version!r}"
    )


def load_v6_session_features(
    record: Mapping[str, Any], case_dir: Path
) -> tuple[SessionFeatures, ...]:
    """Compatibility wrapper for the historical positional-v6 corpus."""
    return load_longmemeval_session_features(
        record,
        case_dir,
        note_identity_version=HISTORICAL_LONGMEMEVAL_NOTE_IDENTITY,
    )


def load_longmemeval_session_features(
    record: Mapping[str, Any],
    case_dir: Path,
    *,
    note_identity_version: str,
) -> tuple[SessionFeatures, ...]:
    """Aggregate notes using the source index for the selected corpus identity."""

    prefix_to_session = note_session_index(
        record,
        note_identity_version=note_identity_version,
    )
    lexical: dict[str, set[str]] = defaultdict(set)
    tags: dict[str, set[str]] = defaultdict(set)
    paths: dict[str, set[str]] = defaultdict(set)
    faceted_paths: dict[str, set[str]] = defaultdict(set)
    note_counts: dict[str, int] = defaultdict(int)

    for path in case_dir.glob("*.md"):
        if path.name == "ontology.md":
            continue
        match = _NOTE_PREFIX.match(path.name)
        if match is None or match.group(1) not in prefix_to_session:
            raise ValueError(
                f"Cannot map {note_identity_version} note to source session: {path}"
            )
        session_id = prefix_to_session[match.group(1)]
        first_line, _, body = path.read_text(encoding="utf-8").partition("\n")
        lexical[session_id].update(filter_tokens(body))
        tag_matches = tuple(TAG_PATTERN.finditer(first_line))
        tag_paths = {tag_match.group(2) for tag_match in tag_matches}
        paths[session_id].update(tag_paths)
        faceted_paths[session_id].update(
            f"{tag_match.group(1) or 'extra'}:{tag_match.group(2)}"
            for tag_match in tag_matches
        )
        tags[session_id].update(
            filter_tokens(" ".join(tag_paths).replace("/", " ").replace("_", " "))
        )
        note_counts[session_id] += 1

    return tuple(
        SessionFeatures(
            session_id=session_id,
            lexical_tokens=frozenset(lexical[session_id]),
            tag_tokens=frozenset(tags[session_id]),
            note_count=note_counts[session_id],
            tag_paths=frozenset(paths[session_id]),
            faceted_tag_paths=frozenset(faceted_paths[session_id]),
        )
        for session_id in sorted(note_counts)
    )
