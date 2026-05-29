"""Single source of truth for tag / topic / filename canonicalization.

Both the extract path (`memory_orchestrator.remember`) and the read path
(`retrieval.extract_tags_from_query`, `graph.build_knowledge_graph`)
must funnel through these helpers, so a value written as `Michael` on
disk matches a value parsed from a query as `michael` -- and a topic
hashed from one path is the same id on the other.

Canonical tag form: `#<category>/<Value>`, with values title-cased and
spaces replaced by `_` so they survive the `[\w/-]+` tag regex.
"""

from __future__ import annotations

import hashlib
import re
from typing import Iterable, List

from .models import FiveWs

CATEGORIES = ("who", "what", "when", "where", "why")
NA = "n/a"

_NON_WORD = re.compile(r"[^\w-]")


def canonical_value(value: str) -> str:
    """Normalize a single tag value into the canonical form.

    Title-cases letters so `michael`, `Michael`, `MICHAEL` collapse to
    `Michael`. Returns "" for empty / `n/a` so callers can drop it.
    Date-shaped values like `2026-05-04` survive unchanged.
    """
    s = (value or "").strip()
    if not s or s.lower() == NA:
        return ""
    if s.startswith("#"):
        s = s.lstrip("#").split("/", 1)[-1]
    s = s.title().replace(" ", "_")
    s = _NON_WORD.sub("", s)
    return s.strip("_-")


def format_tag(category: str, value: str) -> str:
    """Build a `#category/Value` tag from raw inputs."""
    cv = canonical_value(value)
    return f"#{category}/{cv}" if cv else ""


def normalize_category(category: str, raw_values) -> List[str]:
    """Apply canonicalization to every value in a 5W list.

    - Drops `n/a` and empties.
    - Strips any leading `#category/` the LLM may have prepended.
    - De-dupes after canonicalization (case-insensitive collapse).
    - For `who`, always includes `me` so retrieval anchors hold.
    - Tolerates LLM glitches where a 5W field arrives as a bare string
      (`"what": "Apple"` instead of `["Apple"]`); without this guard
      iteration would walk the string char-by-char and emit
      `#what/A`, `#what/P`, ...
    """
    if raw_values is None:
        raw_values = []
    elif isinstance(raw_values, str):
        raw_values = [raw_values]
    seen: dict[str, str] = {}
    for raw in raw_values:
        if not raw or raw == NA:
            continue
        if raw.startswith("#"):
            raw = raw.lstrip("#").split("/", 1)[-1]
        cv = canonical_value(raw)
        if not cv:
            continue
        seen.setdefault(cv.lower(), cv)

    if category == "who":
        seen.setdefault("me", "Me")

    return sorted(seen.values()) if seen else [NA]


def topic_slug(fws: FiveWs) -> str:
    """Human-readable, deterministic slug for a 4W topic.

    Format: `<who>_<what>_<where>_<why>-<hash6>`. The hash6 suffix
    guarantees uniqueness when the readable prefix collides (e.g. two
    topics that share the lead value of every category but differ in
    the tail). The same FiveWs always produces the same slug.
    """
    parts: List[str] = []
    for w in ("who", "what", "where", "why"):
        vals = getattr(fws, w, (NA,))
        if not vals or vals == (NA,):
            continue
        for v in vals:
            cv = canonical_value(v)
            if cv and cv.lower() != "me":
                parts.append(cv)
                break
        else:
            # Only `me` was present; still record it once for who
            if w == "who":
                parts.append("Me")

    readable = "_".join(parts)[:40].strip("_-") or "topic"
    suffix = hashlib.md5(str(fws.to_topic_key()).encode()).hexdigest()[:6]
    return f"{readable}-{suffix}"


def topic_id(fws: FiveWs) -> str:
    """Stable graph node id for a topic; mirrors `topic_slug` exactly."""
    return f"topic:{topic_slug(fws)}"


def filename_for(file_date, fws: FiveWs) -> str:
    """`YYYY-MM-DD-<topic-slug>.md`. Deterministic per (date, topic)."""
    return f"{file_date.isoformat()}-{topic_slug(fws)}.md"
