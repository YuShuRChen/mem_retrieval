"""Note-level ranking, session priors, and context packing for TagGraph."""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Mapping, Sequence

from .filtering import filter_tokens
from .ranking_signals import RankingDocument


QUESTION_STARTS = frozenset(
    "what when where which who whose why how can could did do does is are was "
    "were have has had should would will tell remind".split()
)
TEMPORAL_TERMS = frozenset(
    "today yesterday tomorrow week month year ago last next recently earlier "
    "later first latest before after during since until date time when".split()
)
SPEAKER_HEADING = re.compile(r"^#{2,6}\s+(user|assistant)\s*$", re.IGNORECASE)
SENTENCE = re.compile(r"[^.!?]+[.!?]?")


def answer_bearing_score(body_text: str) -> float:
    """Return zero for transparent question-only notes and one otherwise."""
    content = []
    for line in body_text.splitlines():
        stripped = line.strip()
        if not stripped or SPEAKER_HEADING.match(stripped):
            continue
        if stripped.startswith("**Associated image caption:**"):
            continue
        content.append(stripped)
    text = " ".join(content)
    if not text:
        return 0.0
    clauses = [clause.strip() for clause in SENTENCE.findall(text) if clause.strip()]
    if not clauses:
        return 0.0
    questions = 0
    declarations = 0
    for clause in clauses:
        first = next(iter(filter_tokens(clause)), "")
        if clause.endswith("?") or first in QUESTION_STARTS:
            questions += 1
        elif len(filter_tokens(clause)) >= 2:
            declarations += 1
    return 0.0 if questions and not declarations else 1.0


def temporal_support_score(query: str, document: RankingDocument) -> float:
    """Score whether a note exposes time evidence requested by the query."""
    query_terms = set(re.findall(r"[a-z0-9]+", query.casefold()))
    asks_when = bool(query_terms & TEMPORAL_TERMS)
    if not asks_when:
        return 0.0
    faceted = " ".join(document.faceted_tag_paths).casefold()
    body_terms = set(filter_tokens(document.body_text))
    has_when_tag = "when:" in faceted and "when:n/a" not in faceted
    has_temporal_text = bool(body_terms & TEMPORAL_TERMS)
    has_year = bool(re.search(r"\b(?:19|20)\d{2}\b", document.body_text))
    return min(1.0, 0.5 * has_when_tag + 0.25 * has_temporal_text + 0.25 * has_year)


def aggregate_session_scores(
    note_scores: Mapping[str, float],
    note_sessions: Mapping[str, str],
    *,
    mode: str = "max",
) -> dict[str, float]:
    """Aggregate note relevance into a containing-session prior."""
    grouped: dict[str, list[float]] = defaultdict(list)
    for note_id, score in note_scores.items():
        grouped[note_sessions[note_id]].append(score)
    if mode == "max":
        return {session: max(values) for session, values in grouped.items()}
    if mode == "top3_mean":
        return {
            session: sum(sorted(values, reverse=True)[:3]) / min(3, len(values))
            for session, values in grouped.items()
        }
    raise ValueError(f"unknown session aggregation mode: {mode}")


def add_session_prior(
    note_scores: Mapping[str, float],
    note_sessions: Mapping[str, str],
    *,
    weight: float,
    mode: str = "max",
) -> dict[str, float]:
    if not 0 <= weight <= 1:
        raise ValueError("session prior weight must be between zero and one")
    sessions = aggregate_session_scores(note_scores, note_sessions, mode=mode)
    return {
        note_id: (1 - weight) * score + weight * sessions[note_sessions[note_id]]
        for note_id, score in note_scores.items()
    }


def rank_notes(
    note_scores: Mapping[str, float],
    note_sessions: Mapping[str, str],
    *,
    strategy: str = "note_first",
    session_mode: str = "max",
    session_prior_weight: float = 0.25,
) -> tuple[str, ...]:
    """Order notes directly, by sessions, by round robin, or with a prior."""
    within = lambda note_id: (-note_scores[note_id], note_id)
    if strategy == "note_first":
        return tuple(sorted(note_scores, key=within))
    if strategy == "hybrid":
        hybrid = add_session_prior(
            note_scores, note_sessions, weight=session_prior_weight, mode=session_mode
        )
        return tuple(sorted(hybrid, key=lambda note_id: (-hybrid[note_id], note_id)))

    session_scores = aggregate_session_scores(note_scores, note_sessions, mode=session_mode)
    session_order = sorted(session_scores, key=lambda sid: (-session_scores[sid], sid))
    by_session: dict[str, list[str]] = defaultdict(list)
    for note_id in note_scores:
        by_session[note_sessions[note_id]].append(note_id)
    for notes in by_session.values():
        notes.sort(key=within)
    if strategy == "session_first":
        return tuple(note for session in session_order for note in by_session[session])
    if strategy == "session_diverse":
        ranked = []
        depth = 0
        while True:
            added = False
            for session in session_order:
                notes = by_session[session]
                if depth < len(notes):
                    ranked.append(notes[depth])
                    added = True
            if not added:
                return tuple(ranked)
            depth += 1
    raise ValueError(f"unknown note-ranking strategy: {strategy}")


def pack_token_budget(
    ranked_note_ids: Sequence[str],
    token_counts: Mapping[str, int],
    budget: int,
) -> tuple[str, ...]:
    """Greedily pack ranked notes without splitting a note."""
    if budget < 1:
        raise ValueError("token budget must be positive")
    selected = []
    used = 0
    for note_id in ranked_note_ids:
        cost = token_counts[note_id]
        if cost <= 0:
            raise ValueError("note token counts must be positive")
        if used + cost <= budget:
            selected.append(note_id)
            used += cost
    return tuple(selected)
