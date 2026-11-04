"""Benchmark-independent ordering and packing of ranked memory notes."""

from __future__ import annotations

from collections import defaultdict
import heapq
from typing import Literal, Mapping, Sequence


PackingOrder = Literal["flat", "session_round_robin", "soft_session_diversity"]


def order_for_context(
    ranked_note_ids: Sequence[str],
    note_scores: Mapping[str, float],
    note_sessions: Mapping[str, str],
    *,
    strategy: PackingOrder = "flat",
    session_penalty: float = 0.10,
) -> tuple[str, ...]:
    """Reorder ranked notes for context without consulting relevance labels."""
    ranked = tuple(ranked_note_ids)
    if set(ranked) - note_scores.keys():
        raise ValueError("note_scores must cover every ranked note")
    if set(ranked) - note_sessions.keys():
        raise ValueError("note_sessions must cover every ranked note")
    if session_penalty < 0:
        raise ValueError("session_penalty must be nonnegative")
    if strategy == "flat":
        return ranked

    positions = {note_id: index for index, note_id in enumerate(ranked)}
    if strategy == "session_round_robin":
        by_session: dict[str, list[str]] = defaultdict(list)
        session_order: list[str] = []
        for note_id in ranked:
            session = note_sessions[note_id]
            if session not in by_session:
                session_order.append(session)
            by_session[session].append(note_id)
        output: list[str] = []
        depth = 0
        while len(output) < len(ranked):
            for session in session_order:
                notes = by_session[session]
                if depth < len(notes):
                    output.append(notes[depth])
            depth += 1
        return tuple(output)

    if strategy == "soft_session_diversity":
        by_session: dict[str, list[str]] = defaultdict(list)
        for note_id in ranked:
            by_session[note_sessions[note_id]].append(note_id)
        heap: list[tuple[float, int, str, int]] = []
        for session, notes in by_session.items():
            first = notes[0]
            heapq.heappush(heap, (-note_scores[first], positions[first], session, 0))
        output: list[str] = []
        while heap:
            _, _, session, index = heapq.heappop(heap)
            note_id = by_session[session][index]
            output.append(note_id)
            next_index = index + 1
            if next_index < len(by_session[session]):
                following = by_session[session][next_index]
                adjusted = note_scores[following] - session_penalty * next_index
                heapq.heappush(
                    heap,
                    (-adjusted, positions[following], session, next_index),
                )
        return tuple(output)

    raise ValueError(f"unknown context ordering strategy: {strategy}")


def pack_context(
    ordered_note_ids: Sequence[str],
    token_counts: Mapping[str, int],
    note_sessions: Mapping[str, str],
    budget: int,
    *,
    max_notes_per_session: int | None = None,
) -> tuple[str, ...]:
    """Greedily pack complete notes under token and optional session limits."""
    if budget < 1:
        raise ValueError("token budget must be positive")
    if max_notes_per_session is not None and max_notes_per_session < 1:
        raise ValueError("max_notes_per_session must be positive or None")
    selected: list[str] = []
    used = 0
    session_counts: dict[str, int] = defaultdict(int)
    for note_id in ordered_note_ids:
        cost = token_counts[note_id]
        if cost <= 0:
            raise ValueError("note token counts must be positive")
        session = note_sessions[note_id]
        if (
            max_notes_per_session is not None
            and session_counts[session] >= max_notes_per_session
        ):
            continue
        if used + cost <= budget:
            selected.append(note_id)
            used += cost
            session_counts[session] += 1
    return tuple(selected)
