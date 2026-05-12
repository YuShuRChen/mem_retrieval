import re
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional

from src.methods.tag_graph.models import Note

TAG_PATTERN = re.compile(r"#[\w/-]+")
DATE_PATTERN = re.compile(r"(\d{4})-(\d{2})-(\d{2})")


# def _canonicalize_tag(tag: str) -> str:
#     body = tag.lstrip("#")
#     if "/" not in body:
#         return tag
#     cat, _, val = body.partition("/")
#     if cat not in CATEGORIES:
#         return tag
#     cv = canonical_value(val)
#     return f"#{cat}/{cv}" if cv else tag


def parse_note(raw: dict) -> Note:
    filename = Path(raw["path"]).name
    d = DATE_PATTERN.match(filename)
    if not d:
        raise ValueError(f"Path {raw["path"]} has invalid date format: {d}")
    try:
        file_date = date(int(d.group(1)), int(d.group(2)), int(d.group(3)))
    except ValueError:
        raise ValueError(f"Invalid date in {raw['path']}")

    lines = raw["content"].splitlines()
    if not lines:
        raise ValueError(f"Empty content in {raw['path']}")

    tags = TAG_PATTERN.findall(lines[0])
    if not tags:
        raise ValueError(f"No tags in {raw['path']}")

    body = "\n".join(lines[1:]).strip()
    if not body:
        raise ValueError(f"Empty body in {raw['path']}")

    return Note(
        path=raw["path"],
        date=file_date,
        content=body,
        tags=tags,
    )


def format_note(note: Note) -> str:
    tags = " ".join(note.tags)
    return f"{tags}\n\n{note.content}\n"
