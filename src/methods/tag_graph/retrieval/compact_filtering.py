"""Compact, label-free note filtering utilities for TagGraph."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Literal, Mapping, Sequence

import numpy as np

from .dense_tag_matching import readable_full_path, readable_levels
from .filtering import SessionFeatures, filter_tokens, infer_query_facets
from .tag_candidates import TagNode


CompactScoreMode = Literal["full_path", "level_max", "specificity"]
DEFAULT_LEVEL_THRESHOLD = 0.15
DEFAULT_BODY_FRINGE_DENSE_LIMIT = 96
CONSERVATIVE_GLOBAL_DENSE_LIMIT = 128


@dataclass(frozen=True)
class CompactDenseTagIndex:
    """Dense tag matrices plus case-local specificity weights."""

    nodes: tuple[TagNode, ...]
    full_path_embeddings: np.ndarray
    level_embeddings: tuple[np.ndarray, ...]
    level_weights: tuple[np.ndarray, ...]

    @classmethod
    def build(
        cls,
        nodes: Iterable[TagNode],
        embeddings: Mapping[str, np.ndarray],
        *,
        total_units: int,
    ) -> "CompactDenseTagIndex":
        leaves = tuple(node for node in nodes if node.exact_session_ids)
        if not leaves:
            return cls((), np.empty((0, 0), dtype=np.float32), (), ())
        full = np.stack(
            [embeddings[readable_full_path(node)] for node in leaves]
        ).astype(np.float32, copy=False)
        units_by_level: dict[str, set[str]] = {}
        for node in leaves:
            for text in readable_levels(node):
                units_by_level.setdefault(text, set()).update(node.exact_session_ids)
        level_embeddings = []
        level_weights = []
        for node in leaves:
            texts = readable_levels(node)
            level_embeddings.append(
                np.stack([embeddings[text] for text in texts]).astype(
                    np.float32, copy=False
                )
            )
            level_weights.append(
                np.asarray(
                    [
                        math.log((total_units + 1) / (len(units_by_level[text]) + 1))
                        + 1
                        for text in texts
                    ],
                    dtype=np.float32,
                )
            )
        return cls(leaves, full, tuple(level_embeddings), tuple(level_weights))

    def scores(
        self,
        query_embedding: np.ndarray,
        *,
        mode: CompactScoreMode,
    ) -> np.ndarray:
        if not self.nodes:
            return np.empty((0,), dtype=np.float32)
        full_scores = self.full_path_embeddings @ query_embedding
        if mode == "full_path":
            return full_scores
        level_max = np.asarray(
            [float(np.max(matrix @ query_embedding)) for matrix in self.level_embeddings],
            dtype=np.float32,
        )
        if mode == "level_max":
            return level_max
        if mode != "specificity":
            raise ValueError(f"unknown compact tag score mode: {mode}")

        specific_scores = []
        for matrix, weights in zip(
            self.level_embeddings, self.level_weights, strict=True
        ):
            similarities = matrix @ query_embedding
            weighted = similarities * weights
            count = min(2, len(weighted))
            selected = np.argpartition(weighted, -count)[-count:]
            denominator = float(np.sum(weights[selected]))
            specific_scores.append(
                float(np.sum(similarities[selected] * weights[selected]) / denominator)
                if denominator
                else 0.0
            )
        return 0.65 * full_scores + 0.35 * np.asarray(
            specific_scores, dtype=np.float32
        )

    def candidates(
        self,
        scores: np.ndarray,
        *,
        threshold: float,
        facet_margin: float | None = None,
        query: str | None = None,
        inferred_facets_only: bool = False,
    ) -> frozenset[str]:
        """Return notes reached by tags meeting absolute and relative gates."""
        if len(scores) != len(self.nodes):
            raise ValueError("score vector does not match compact tag index")
        allowed_facets = infer_query_facets(query or "") if inferred_facets_only else None
        best_by_facet: dict[str, float] = {}
        if facet_margin is not None:
            for node, score in zip(self.nodes, scores, strict=True):
                best_by_facet[node.facet] = max(
                    best_by_facet.get(node.facet, -math.inf), float(score)
                )
        selected: set[str] = set()
        for node, score in zip(self.nodes, scores, strict=True):
            value = float(score)
            if value < threshold:
                continue
            if allowed_facets and node.facet not in allowed_facets:
                continue
            if (
                facet_margin is not None
                and value < best_by_facet[node.facet] - facet_margin
            ):
                continue
            selected.update(node.exact_session_ids)
        return frozenset(selected)


def idf_body_scores(
    query: str,
    features: Sequence[SessionFeatures],
) -> dict[str, float]:
    """Score note bodies by query-term IDF coverage."""
    query_terms = filter_tokens(query)
    if not query_terms:
        return {feature.session_id: 0.0 for feature in features}
    document_frequency = {
        term: sum(term in feature.lexical_tokens for feature in features)
        for term in query_terms
    }
    weights = {
        term: math.log((len(features) + 1) / (document_frequency[term] + 1)) + 1
        for term in query_terms
    }
    denominator = sum(weights.values())
    return {
        feature.session_id: (
            sum(weights[term] for term in query_terms & feature.lexical_tokens)
            / denominator
            if denominator
            else 0.0
        )
        for feature in features
    }


def top_positive_ids(
    scores: Mapping[str, float],
    limit: int,
) -> frozenset[str]:
    """Return up to ``limit`` positive-scoring IDs with deterministic ties."""
    if limit < 1:
        raise ValueError("limit must be positive")
    ranked = sorted(scores, key=lambda unit_id: (-scores[unit_id], unit_id))
    return frozenset(unit_id for unit_id in ranked[:limit] if scores[unit_id] > 0)


def body_fringe_recovery_candidates(
    baseline: frozenset[str],
    *,
    body_overlap: frozenset[str],
    dense_body_scores: Mapping[str, float],
    limit: int = DEFAULT_BODY_FRINGE_DENSE_LIMIT,
) -> frozenset[str]:
    """Recover a bounded dense subset of lexical body-overlap notes."""
    fringe = body_overlap - baseline
    recovered = top_positive_ids(
        {unit_id: dense_body_scores[unit_id] for unit_id in fringe}, limit
    )
    return baseline | recovered


def high_recall_filter_candidates(
    *,
    index: CompactDenseTagIndex,
    query_embedding: np.ndarray,
    lexical_tag_candidates: frozenset[str],
    body_overlap: frozenset[str],
    facet_candidates: frozenset[str],
    dense_body_scores: Mapping[str, float],
    level_threshold: float = DEFAULT_LEVEL_THRESHOLD,
    body_fringe_limit: int = DEFAULT_BODY_FRINGE_DENSE_LIMIT,
) -> frozenset[str]:
    """Build the frozen model-agnostic high-recall candidate pool.

    Dense level matches and lexical tag matches form the base.  Facets are a
    zero-evidence fallback only.  A bounded body-embedding fringe then recovers
    notes that share meaningful query terms but have weak tags.
    """
    level_scores = index.scores(query_embedding, mode="level_max")
    baseline = set(index.candidates(level_scores, threshold=level_threshold))
    baseline.update(lexical_tag_candidates)
    if not lexical_tag_candidates and not body_overlap:
        baseline.update(facet_candidates)
    return body_fringe_recovery_candidates(
        frozenset(baseline),
        body_overlap=body_overlap,
        dense_body_scores=dense_body_scores,
        limit=body_fringe_limit,
    )


def conservative_recovery_candidates(
    standard: frozenset[str],
    *,
    body_overlap: frozenset[str],
    dense_body_scores: Mapping[str, float],
    global_dense_limit: int = CONSERVATIVE_GLOBAL_DENSE_LIMIT,
) -> frozenset[str]:
    """Add label-free lexical and global semantic recovery to a standard pool.

    This is intentionally a recall-ceiling policy rather than the default: it
    retains every lexical body overlap and a bounded global dense body set.
    """
    return standard | body_overlap | top_positive_ids(
        dense_body_scores, global_dense_limit
    )
