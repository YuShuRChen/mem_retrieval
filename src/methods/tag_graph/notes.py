"""Read .md files from disk into Note objects.

Bridges the file system to the schema in `models.py`. Five-W extraction
and graph construction happen later in `graph.py` (GraphEngine.build);
this module only does parsing, no graph logic.
"""

import re
from datetime import date
from pathlib import Path

from src.methods.tag_graph.models import Note
from src.methods.tag_graph.canonical import CATEGORIES, canonical_value

TAG_PATTERN = re.compile(r"#[\w/-]+")
DATE_PATTERN = re.compile(r"(\d{4})-(\d{2})-(\d{2})")


def _canonicalize_tag(tag: str) -> str:
    """Apply the shared canonical form to a `#cat/Value` tag from disk.

    Tags outside the 5W categories pass through unchanged so freeform
    user tags keep working.
    """
    body = tag.lstrip("#")
    if "/" not in body:
        return tag
    cat, _, val = body.partition("/")
    if cat not in CATEGORIES:
        return tag
    cv = canonical_value(val)
    return f"#{cat}/{cv}" if cv else tag


def load_notes(directory: Path) -> list[Note]:
    """Return Note objects for every .md file in directory.

    - Filename `YYYY-MM-DD-<slug>.md` → Note.date parsed from prefix.
    - All `#tag` occurrences in the body → Note.tags (in order, may repeat).
    - Non-.md files and unreadable files are skipped silently.
    - Missing/invalid directory returns [].
    """
    if not directory.is_dir():
        return []
    notes: list[Note] = []
    for p in sorted(directory.iterdir()):
        if p.suffix != ".md" or not p.is_file():
            continue
        try:
            content = p.read_text(encoding="utf-8")
        except OSError:
            continue
        tags = [_canonicalize_tag(t) for t in TAG_PATTERN.findall(content)]
        m = DATE_PATTERN.search(p.name)
        d = date(int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else None
        notes.append(Note(path=p.name, content=content, tags=tags, date=d))
    return notes
