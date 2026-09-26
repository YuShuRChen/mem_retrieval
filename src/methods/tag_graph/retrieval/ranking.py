"""Deterministic session ranking from note-body and tag-token evidence."""

from __future__ import annotations

import math
from typing import Iterable

from src.methods.tag_graph.token_comparison import GENERIC_ROOT_TOKENS, comparison_tokens

from .filtering import SessionFeatures, TokenNormalization, filter_tokens


class SessionRanker:
    """Score all indexed sessions once, then order any candidate subset.

    Each matching query word contributes its session-level IDF for body and
    tags separately. Statistics always come from the full indexed case, so
    filtering cannot change a surviving session's score.
    """

    def __init__(
        self,
        sessions: Iterable[SessionFeatures],
        *,
        normalization: TokenNormalization = "morphological",
    ) -> None:
        if normalization not in ("exact", "morphological"):
            raise ValueError(f"Unsupported token normalization: {normalization}")
        self.sessions = tuple(sessions)
        self.normalization = normalization
        ids = [session.session_id for session in self.sessions]
        if len(ids) != len(set(ids)):
            raise ValueError("Session IDs must be unique within a case")
        self.features = {
            session.session_id: (
                comparison_tokens(" ".join(session.lexical_tokens)),
                comparison_tokens(" ".join(session.tag_tokens)),
            ) if normalization == "morphological" else (
                session.lexical_tokens,
                session.tag_tokens,
            )
            for session in self.sessions
        }

    def score_all(self, query: str) -> dict[str, float]:
        """Return scores without using candidate sets or gold labels."""
        query_words = filter_tokens(query)
        forms = {
            word: (comparison_tokens(word) - GENERIC_ROOT_TOKENS) | {word}
            if self.normalization == "morphological" else frozenset({word})
            for word in query_words
        }
        count = len(self.sessions)
        scores = {session.session_id: 0.0 for session in self.sessions}
        for word in sorted(forms):
            word_forms = forms[word]
            body_matches = {
                session_id for session_id, (body, _) in self.features.items()
                if word_forms & body
            }
            tag_matches = {
                session_id for session_id, (_, tags) in self.features.items()
                if word_forms & tags
            }
            body_idf = math.log((count + 1) / (len(body_matches) + 1)) + 1
            tag_idf = math.log((count + 1) / (len(tag_matches) + 1)) + 1
            for session_id in body_matches:
                scores[session_id] += body_idf
            for session_id in tag_matches:
                scores[session_id] += tag_idf
        return scores

    @staticmethod
    def rank(scores: dict[str, float], candidates: Iterable[str]) -> tuple[str, ...]:
        """Return all candidates ordered by score, then stable session ID."""
        candidate_ids = frozenset(candidates)
        missing = candidate_ids - scores.keys()
        if missing:
            raise ValueError(f"Unknown candidate session IDs: {sorted(missing)}")
        return tuple(sorted(candidate_ids, key=lambda session_id: (-scores[session_id], session_id)))

    @staticmethod
    def rank_with_tag_bonus(
        scores: dict[str, float],
        candidates: Iterable[str],
        tag_matched: Iterable[str],
        *,
        bonus: float,
    ) -> tuple[str, ...]:
        """Apply a soft tag-provenance bonus to full-corpus base scores.

        Base scores are scaled by the maximum across *all* indexed sessions,
        so changing the candidate set does not change surviving scores. A
        bonus of 0.1 adds ten percent of that full-corpus maximum to a
        tag-matched candidate.
        """
        if not math.isfinite(bonus) or bonus < 0:
            raise ValueError("bonus must be finite and nonnegative")
        candidate_ids = frozenset(candidates)
        missing = candidate_ids - scores.keys()
        if missing:
            raise ValueError(f"Unknown candidate session IDs: {sorted(missing)}")
        tagged = frozenset(tag_matched)
        maximum = max(scores.values(), default=0.0)
        denominator = maximum if maximum > 0 else 1.0
        return tuple(sorted(
            candidate_ids,
            key=lambda session_id: (
                -(scores[session_id] / denominator + bonus * (session_id in tagged)),
                session_id,
            ),
        ))
