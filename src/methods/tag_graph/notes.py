import hashlib
import re
from datetime import date
from pathlib import Path
from typing import List, Tuple

from .canonical import format_tag, parse_tag, get_topic_id, CATEGORIES, TAG_PATTERN
from .models import Note, FiveWs, NA

DATE_PATTERN = re.compile(r"(\d{4})-(\d{2})-(\d{2})(?:-(\d{3}))?")


def parse_note(raw: dict) -> Note:
    """Parses a dictionary ({"path": str, "content": str}) into a Note."""
    filepath = Path(raw["path"])
    d = DATE_PATTERN.match(filepath.name)
    if not d:
        raise ValueError(f"Path {raw['path']} has invalid date format")
    try:
        file_date = date(int(d.group(1)), int(d.group(2)), int(d.group(3)))
        turn = int(d.group(4)) if d.group(4) else 0
    except ValueError:
        raise ValueError(f"Invalid date in {raw['path']}")

    lines = raw["content"].splitlines()
    if not lines:
        raise ValueError(f"Empty content in {raw['path']}")

    tags_strings = [m.group(0) for m in re.finditer(TAG_PATTERN, lines[0])]
    tags = []
    fws = {cat: [] for cat in CATEGORIES}
    extra_tags = []
    for s in tags_strings:
        cat, tag = parse_tag(s)
        tags.append((cat, tag))
        if cat in CATEGORIES:
            fws[cat].append(tag)
        else:
            extra_tags.append(tag)

    five_ws = FiveWs(**fws)

    if not tags:
        raise ValueError(f"No tags in {raw['path']}")
    for cat in CATEGORIES:
        if not getattr(five_ws, cat):
            raise ValueError(f"No {cat} tags in {raw['path']}")

    body = "\n".join(lines[1:]).strip()
    if not body:
        raise ValueError(f"Empty body in {raw['path']}")

    return Note(
        path=filepath,
        date=file_date,
        turn=turn,
        content=body,
        tags=tags,
        five_ws=five_ws,
        extra_tags=extra_tags
    )


def to_filename(file_date: date, fws: FiveWs, max_len: int = 150, turn: int = 0) -> str:
    groups: List[List[str]] = []
    for cat in CATEGORIES:
        vals = [v.split("/")[-1] for v in getattr(fws, cat, []) if v and v != NA and v.lower() != "me"]
        if vals:
            groups.append(vals)

    h = hashlib.md5(get_topic_id(fws).encode()).hexdigest()[:6]
    prefix = f"{file_date.isoformat()}-"
    if turn is not None:
        prefix += f"{turn:03d}-"
    suffix = f"-{h}.md"
    tag_len = max_len - len(prefix) - len(suffix)

    while True:
        current_name = "-".join(["-".join(g) for g in groups]).replace("--", "-").strip("-")
        if len(current_name) <= tag_len or not groups:
            if not groups:
                current_name = "note"
            break

        longest_group = max(groups, key=len)
        if len(longest_group) > 1:
            longest_group.pop()
        else:
            groups.pop()

    return f"{prefix}{current_name}{suffix}"


def to_note(tags: List[Tuple[str, str]], content: str) -> str:
    """Formats tags and content into a string to be written to file."""
    tag_strings = [format_tag(cat, tag) for cat, tag in tags]
    tags_string = " ".join(tag_strings)
    return f"{tags_string}\n\n{content}\n"
