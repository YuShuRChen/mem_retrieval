"""Build retrieval features from indexed note text without benchmark labels."""

from __future__ import annotations

from typing import Iterable, Protocol, Sequence

from src.methods.tag_graph.canonical import TAG_PATTERN

from .filtering import SessionFeatures, filter_tokens


class TextNote(Protocol):
    text: str


class NoteUnit(Protocol):
    unit_id: str
    notes: Sequence[TextNote]


def build_session_features(
    units: Iterable[NoteUnit],
    *,
    include_body: bool = True,
) -> tuple[SessionFeatures, ...]:
    """Convert note or session units into reusable retrieval features.

    Tags are parsed only from each note's header line. Body tokens exclude
    that header so tag and note-text evidence remain separate channels. Set
    ``include_body=False`` for a tag-only experiment that should avoid even
    constructing body features.
    """
    features = []
    for unit in units:
        paths: set[str] = set()
        faceted: set[str] = set()
        texts = []
        for note in unit.notes:
            first_line, separator, body = note.text.partition("\n")
            if separator:
                texts.append(body)
            for match in TAG_PATTERN.finditer(first_line):
                path = match.group(2)
                if path == "n/a":
                    continue
                paths.add(path)
                faceted.add(f"{match.group(1) or 'extra'}:{path}")
        features.append(
            SessionFeatures(
                session_id=unit.unit_id,
                lexical_tokens=(
                    filter_tokens("\n".join(texts))
                    if include_body
                    else frozenset()
                ),
                tag_tokens=filter_tokens(
                    " ".join(paths).replace("/", " ").replace("_", " ")
                ),
                note_count=len(unit.notes),
                tag_paths=frozenset(paths),
                faceted_tag_paths=frozenset(faceted),
            )
        )
    return tuple(features)
