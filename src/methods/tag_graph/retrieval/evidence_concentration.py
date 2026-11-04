"""Benchmark-independent set reranking for compact evidence contexts."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Mapping, Sequence

from .filtering import filter_tokens
from .ranking_signals import RankingDocument


@dataclass
class EvidenceConcentrationContext:
    """Reusable lexical state shared by concentration-ranking conditions."""

    query_terms: frozenset[str]
    body_terms: Mapping[str, frozenset[str]]
    relevance_terms: Mapping[str, frozenset[str]]
    _overlap_cache: dict[tuple[str, str], float] = field(default_factory=dict)

    def overlap(self, left: str, right: str) -> float:
        """Return symmetric token containment for duplicate suppression."""
        key = tuple(sorted((left, right)))
        cached = self._overlap_cache.get(key)
        if cached is not None:
            return cached
        left_terms = self.body_terms[left]
        right_terms = self.body_terms[right]
        denominator = min(len(left_terms), len(right_terms))
        value = (
            len(left_terms & right_terms) / denominator if denominator else 0.0
        )
        self._overlap_cache[key] = value
        return value


def build_evidence_concentration_context(
    query: str,
    documents: Sequence[RankingDocument],
) -> EvidenceConcentrationContext:
    body_terms = {
        document.unit_id: filter_tokens(document.body_text)
        for document in documents
    }
    relevance_terms = {
        document.unit_id: filter_tokens(
            document.body_text
            + "\n"
            + " ".join(document.tag_paths).replace("/", " ").replace("_", " ")
        )
        for document in documents
    }
    return EvidenceConcentrationContext(
        query_terms=filter_tokens(query),
        body_terms=body_terms,
        relevance_terms=relevance_terms,
    )


def rerank_for_evidence_concentration(
    base_scores: Mapping[str, float],
    note_sessions: Mapping[str, str],
    context: EvidenceConcentrationContext,
    *,
    duplicate_penalty: float = 0.0,
    aspect_coverage_bonus: float = 0.0,
    session_repeat_penalty: float = 0.0,
    depth: int = 24,
) -> tuple[str, ...]:
    """Greedily improve the first ``depth`` notes without using gold labels.

    The reranker rewards coverage of query terms not covered by earlier notes,
    penalizes body text substantially contained in an earlier note, and can
    apply a soft repeated-session penalty. The untouched base order is appended
    after the reranked prefix so downstream callers retain a complete ranking.
    """
    for name, value in (
        ("duplicate_penalty", duplicate_penalty),
        ("aspect_coverage_bonus", aspect_coverage_bonus),
        ("session_repeat_penalty", session_repeat_penalty),
    ):
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be between zero and one")
    if depth < 1:
        raise ValueError("depth must be positive")
    if base_scores.keys() != note_sessions.keys():
        raise ValueError("scores and note sessions must cover identical notes")
    if base_scores.keys() != context.body_terms.keys():
        raise ValueError("scores and concentration context must cover identical notes")

    base_order = tuple(sorted(base_scores, key=lambda item: (-base_scores[item], item)))
    remaining = set(base_order)
    selected: list[str] = []
    covered_query_terms: set[str] = set()
    session_counts: dict[str, int] = defaultdict(int)
    base_position = {note_id: index for index, note_id in enumerate(base_order)}
    maximum_duplicate = {note_id: 0.0 for note_id in base_order}

    for _ in range(min(depth, len(base_order))):
        best_note = None
        best_key = None
        for note_id in remaining:
            terms = context.relevance_terms[note_id]
            uncovered = (
                len((terms & context.query_terms) - covered_query_terms)
                / len(context.query_terms)
                if context.query_terms else 0.0
            )
            duplicate = maximum_duplicate[note_id]
            repeat_count = session_counts[note_sessions[note_id]]
            repeated_session = repeat_count / (repeat_count + 1) if repeat_count else 0.0
            adjusted = (
                base_scores[note_id]
                + aspect_coverage_bonus * uncovered
                - duplicate_penalty * duplicate
                - session_repeat_penalty * repeated_session
            )
            key = (adjusted, base_scores[note_id], -base_position[note_id], note_id)
            if best_key is None or key > best_key:
                best_note = note_id
                best_key = key
        assert best_note is not None
        selected.append(best_note)
        remaining.remove(best_note)
        for note_id in remaining:
            maximum_duplicate[note_id] = max(
                maximum_duplicate[note_id], context.overlap(note_id, best_note)
            )
        covered_query_terms.update(
            context.relevance_terms[best_note] & context.query_terms
        )
        session_counts[note_sessions[best_note]] += 1

    selected_set = set(selected)
    return tuple((*selected, *(note for note in base_order if note not in selected_set)))
