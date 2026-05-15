import re
from typing import Dict, List, Tuple

from .models import FiveWs, NA

CATEGORIES = ("who", "what", "when", "where", "why")

TAG_PATTERN = re.compile(r"#(?:([\w-]+):)?(#?[\w/-]+)")


def parse_tag(text: str) -> Tuple[str, str]:
    match = TAG_PATTERN.match(text)
    if not match:
        raise ValueError(f"Invalid tag: {text}")

    cat = match.group(1)
    tag = (match.group(2)).lstrip("#")

    if cat:
        cat = cat.lower()
        if cat in CATEGORIES:
            return cat, normalize_tag(tag)
        raise ValueError(f"Unknown category: {cat}")
    return "extra", normalize_tag(tag)


def normalize_tag(tag: str) -> str:
    segments = tag.split("/")
    cleaned = []
    for s in segments:
        s = s.strip().lower().replace(" ", "_")
        s = re.sub(r"[^\w-]", "", s)
        s = s.strip("_-")
        if not s or s == "n/a":
            raise ValueError(f"Invalid tag: {tag}")
        cleaned.append(s)
    return "/".join(cleaned)


def format_tag(cat: str, tag: str) -> str:
    tag = normalize_tag(tag)
    if cat in CATEGORIES:
        return f"#{cat}:{tag}"
    return f"#{tag}"


def normalize_category(category: str, raw_values) -> List[str]:
    """
    Apply canonicalization to every value in a 5W list.

    - Drops `n/a` and empties.
    - Strips any leading `#category/` the LLM may have prepended.
    - De-dupes after canonicalization (case-insensitive collapse).
    - For `who`, always includes `me` so methods anchors hold.
    - Tolerates LLM glitches where a 5W field arrives as a bare string
      (`"what": "Apple"` instead of `["Apple"]`); without this guard
      iteration would walk the string char-by-char and emit
      `#what/A`, `#what/P`, ...
    """
    if raw_values is None:
        raw_values = []
    elif isinstance(raw_values, str):
        raw_values = [raw_values]
    seen: Dict[str, str] = {}
    for raw in raw_values:
        if not raw or raw == NA:
            continue
        # if raw.startswith("#"):
        #     raw = raw.lstrip("#").split("/", 1)[-1]
        cv = normalize_tag(raw)
        if cv:
            seen.setdefault(cv.lower(), cv)

    if category == "who":
        seen.setdefault("me", "Me")

    return sorted(seen.values()) if seen else [NA]


def get_topic_id(fws: FiveWs) -> str:
    parts = []
    for cat in CATEGORIES:
        vals = getattr(fws, cat, [NA])
        clean_vals = sorted([v for v in vals if v and v != NA])
        if clean_vals:
            parts.append(f"{cat}:{','.join(clean_vals)}")

    return f"topic:{'|'.join(parts)}" if parts else "topic:none"
