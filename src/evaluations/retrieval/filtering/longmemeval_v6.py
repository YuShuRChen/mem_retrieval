"""Map frozen LongMemEval v6 notes to source sessions for filter evaluation.

This reproduces the positional v6 note prefixes without using the current
role-aware adapter. It is deliberately limited to evaluating historical data.
"""

import re
import unicodedata
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

from src.methods.tag_graph.canonical import TAG_PATTERN
from src.methods.tag_graph.retrieval.filtering import SessionFeatures, filter_tokens


_NOTE_PREFIX = re.compile(r"^(\d{4}-\d{2}-\d{2}-\d{3}-)")
_DATE_FORMAT = "%Y/%m/%d (%a) %H:%M"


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


def load_v6_session_features(
    record: Mapping[str, Any], case_dir: Path
) -> tuple[SessionFeatures, ...]:
    """Aggregate the existing notes by session, failing on unmapped files."""
    prefix_to_session = v6_note_session_index(record)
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
            raise ValueError(f"Cannot map v6 note to source session: {path}")
        session_id = prefix_to_session[match.group(1)]
        first_line, _, body = path.read_text(encoding="utf-8").partition("\n")
        lexical[session_id].update(filter_tokens(body))
        tag_matches = tuple(TAG_PATTERN.finditer(first_line))
        tag_paths = {match.group(2) for match in tag_matches}
        paths[session_id].update(tag_paths)
        faceted_paths[session_id].update(
            f"{match.group(1) or 'extra'}:{match.group(2)}"
            for match in tag_matches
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
