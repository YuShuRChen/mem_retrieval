"""Label-free graded filtering scores for TagGraph notes."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Literal, Mapping, Sequence

import numpy as np

from .compact_filtering import CompactDenseTagIndex
from .filtering import infer_query_facets


SYSTEMATIC_TIER_THRESHOLDS = (0.15, 0.20, 0.25, 0.30, 0.35)
SYSTEMATIC_TIER_ORDERS = (
    "full_first",
    "body_before_single",
    "corroborated",
)
SYSTEMATIC_TIER_WITHIN = ("native", "level_max", "full_path", "all_signals")


def systematic_tier_strategy_name(
    threshold: float,
    order: str,
    within: str,
) -> str:
    return f"grid_t{int(round(threshold * 100)):02d}_{order}_{within}"


SYSTEMATIC_TIER_STRATEGIES = tuple(
    systematic_tier_strategy_name(threshold, order, within)
    for threshold in SYSTEMATIC_TIER_THRESHOLDS
    for order in SYSTEMATIC_TIER_ORDERS
    for within in SYSTEMATIC_TIER_WITHIN
)
UNIVERSAL_TIER_STRATEGY = systematic_tier_strategy_name(
    0.25, "full_first", "all_signals"
)


GRADED_FILTER_STRATEGIES = (
    "level_max",
    "full_path",
    "leaf_level",
    "depth_bonus",
    "rarity_bonus",
    "level_agreement",
    "full_level_blend",
    "raw_content_blend",
    "facet_bonus",
    "multi_tag_support",
    "generic_corroboration",
    "all_signals",
    "tier_full_first",
    "tier_body_before_single",
    "tier_corroborated",
    "tier_strict_full",
    "tier_full20_first",
    "tier_full25_first",
    "tier_full30_first",
    "tier_full25_body_before_single",
    "tier_full25_corroborated",
    "tier_full20_all_signals",
    "tier_full25_all_signals",
    "tier_full30_all_signals",
    *SYSTEMATIC_TIER_STRATEGIES,
)


def _unit_scores(unit_ids: Sequence[str]) -> dict[str, float]:
    return {unit_id: -1.0 for unit_id in unit_ids}


def _max_assign(
    scores: dict[str, float],
    unit_ids: Sequence[str] | frozenset[str],
    value: float,
) -> None:
    for unit_id in unit_ids:
        scores[unit_id] = max(scores.get(unit_id, -1.0), value)


def _bounded(value: float) -> float:
    """Map a cosine-like value to a stable within-tier interval."""
    return min(0.999, max(0.0, (value + 1.0) / 2.0))


def _tier_score(tier: int, within_tier: float) -> float:
    """Encode lexicographic tier ordering as a sortable scalar."""
    return float(tier) + _bounded(within_tier)


def _systematic_tier(
    *,
    order: Literal["full_first", "body_before_single", "corroborated"],
    full: float,
    full_threshold: float,
    multiple_pass: bool,
    multiple_score: float,
    specific_pass: bool,
    specific_score: float,
    broad_pass: bool,
    broad_score: float,
    body_pass: bool,
    body_score: float,
    corroborated_pass: bool,
) -> tuple[int, float]:
    """Return an absolute tier and its native evidence score."""
    if full >= full_threshold:
        return 6, full
    if order == "corroborated" and corroborated_pass:
        return 5, max(broad_score, body_score)
    if multiple_pass:
        return 4, multiple_score
    if specific_pass:
        return 3, specific_score
    if order == "body_before_single" and body_pass:
        return 2, body_score
    if broad_pass:
        return (2 if order != "body_before_single" else 1), broad_score
    if body_pass:
        return 1, body_score
    return 0, broad_score


def graded_filter_scores(
    *,
    index: CompactDenseTagIndex,
    unit_ids: Sequence[str],
    query: str,
    query_embedding: np.ndarray,
    content_query_embedding: np.ndarray,
    lexical_ids: frozenset[str],
    body_idf_scores: Mapping[str, float],
    body_dense_scores: Mapping[str, float],
    level_threshold: float = 0.15,
) -> dict[str, dict[str, float]]:
    """Return one comparable initial score per note for each strategy.

    Gold labels are deliberately absent.  Scores combine tag depth, tag
    specificity, agreement among hierarchy levels, and independent lexical or
    body support.  They are intended for cutoff curves and as ranking priors;
    they do not impose a candidate budget themselves.
    """
    output = {
        strategy: _unit_scores(unit_ids) for strategy in GRADED_FILTER_STRATEGIES
    }
    if not index.nodes:
        return output

    facets = infer_query_facets(query)
    maximum_weight = max(
        (float(np.max(weights)) for weights in index.level_weights if len(weights)),
        default=1.0,
    )
    specificity_denominator = max(maximum_weight - 1.0, 1e-9)
    support_counts: dict[str, int] = defaultdict(int)
    best_metadata: dict[str, tuple[float, float, float, float]] = {}
    multiple_level_scores = _unit_scores(unit_ids)
    specific_level_scores = _unit_scores(unit_ids)

    for node_index, node in enumerate(index.nodes):
        raw_levels = index.level_embeddings[node_index] @ query_embedding
        content_levels = (
            index.level_embeddings[node_index] @ content_query_embedding
        )
        full = float(index.full_path_embeddings[node_index] @ query_embedding)
        best_index = int(np.argmax(raw_levels))
        best = float(raw_levels[best_index])
        content_best = float(np.max(content_levels))
        leaf = float(raw_levels[-1])
        ordered = np.sort(raw_levels)
        second = float(ordered[-2]) if len(ordered) > 1 else best
        top_two_mean = (best + second) / 2
        depth = (best_index + 1) / len(raw_levels)
        raw_specificity = float(index.level_weights[node_index][best_index])
        specificity = min(
            1.0, max(0.0, (raw_specificity - 1.0) / specificity_denominator)
        )
        agreement = float(np.mean(raw_levels >= level_threshold))
        matching_levels = int(np.sum(raw_levels >= level_threshold))
        facet_aligned = 1.0 if facets and node.facet in facets else 0.0

        node_scores = {
            "level_max": best,
            "full_path": full,
            "leaf_level": leaf,
            "depth_bonus": best + 0.10 * depth,
            "rarity_bonus": best + 0.10 * specificity,
            "level_agreement": 0.65 * best + 0.35 * top_two_mean,
            "full_level_blend": 0.60 * best + 0.40 * full,
            "raw_content_blend": 0.60 * best + 0.40 * content_best,
            "facet_bonus": best + 0.05 * facet_aligned,
        }
        for strategy, value in node_scores.items():
            _max_assign(output[strategy], node.exact_session_ids, value)
        if matching_levels >= 2:
            _max_assign(multiple_level_scores, node.exact_session_ids, top_two_mean)
        if best >= level_threshold and (depth >= 0.67 or specificity >= 0.50):
            _max_assign(specific_level_scores, node.exact_session_ids, best)
        for unit_id in node.exact_session_ids:
            if best >= level_threshold:
                support_counts[unit_id] += 1
            previous = best_metadata.get(unit_id)
            if previous is None or best > previous[0]:
                best_metadata[unit_id] = (best, second, depth, specificity)

    maximum_support = max(support_counts.values(), default=1)
    support_denominator = math.log1p(maximum_support) or 1.0
    for unit_id in unit_ids:
        best, second, depth, specificity = best_metadata.get(
            unit_id, (-1.0, -1.0, 0.0, 0.0)
        )
        full = output["full_path"][unit_id]
        lexical = 1.0 if unit_id in lexical_ids else 0.0
        body_idf = float(body_idf_scores.get(unit_id, 0.0))
        body_dense = float(body_dense_scores.get(unit_id, -1.0))
        body_dense_positive = max(0.0, body_dense)
        support = math.log1p(support_counts.get(unit_id, 0)) / support_denominator
        output["multi_tag_support"][unit_id] = best + 0.08 * support

        corroborated = (
            second >= level_threshold
            or full >= level_threshold
            or lexical > 0
            or body_idf > 0
            or body_dense >= level_threshold
        )
        generic = depth < 0.67 and specificity < 0.34
        output["generic_corroboration"][unit_id] = (
            best - 0.12 if generic and not corroborated else best
        )
        output["all_signals"][unit_id] = (
            0.42 * best
            + 0.16 * full
            + 0.10 * second
            + 0.07 * depth
            + 0.07 * specificity
            + 0.05 * support
            + 0.04 * lexical
            + 0.05 * body_idf
            + 0.04 * body_dense_positive
        )

        full_pass = full >= level_threshold
        strict_full_pass = full >= 0.25
        multiple_score = multiple_level_scores[unit_id]
        multiple_pass = multiple_score >= level_threshold
        specific_score = specific_level_scores[unit_id]
        specific_pass = specific_score >= level_threshold
        broad_pass = best >= level_threshold
        body_score = max(body_idf, body_dense_positive)
        body_pass = body_idf >= 0.25 or body_dense >= level_threshold
        lexical_pass = lexical > 0
        corroborated_pass = broad_pass and (lexical_pass or body_pass)

        # Full-path evidence is always the highest tier.  Other variants test
        # where body and corroborated evidence belong below that hard order.
        if full_pass:
            output["tier_full_first"][unit_id] = _tier_score(5, full)
        elif multiple_pass:
            output["tier_full_first"][unit_id] = _tier_score(4, multiple_score)
        elif specific_pass:
            output["tier_full_first"][unit_id] = _tier_score(3, specific_score)
        elif broad_pass:
            output["tier_full_first"][unit_id] = _tier_score(2, best)
        elif body_pass:
            output["tier_full_first"][unit_id] = _tier_score(1, body_score)
        else:
            output["tier_full_first"][unit_id] = _tier_score(0, best)

        if full_pass:
            output["tier_body_before_single"][unit_id] = _tier_score(5, full)
        elif multiple_pass:
            output["tier_body_before_single"][unit_id] = _tier_score(
                4, multiple_score
            )
        elif specific_pass:
            output["tier_body_before_single"][unit_id] = _tier_score(
                3, specific_score
            )
        elif body_pass:
            output["tier_body_before_single"][unit_id] = _tier_score(2, body_score)
        elif broad_pass:
            output["tier_body_before_single"][unit_id] = _tier_score(1, best)
        else:
            output["tier_body_before_single"][unit_id] = _tier_score(0, best)

        if full_pass:
            output["tier_corroborated"][unit_id] = _tier_score(6, full)
        elif corroborated_pass:
            output["tier_corroborated"][unit_id] = _tier_score(
                5, max(best, body_score)
            )
        elif multiple_pass:
            output["tier_corroborated"][unit_id] = _tier_score(4, multiple_score)
        elif specific_pass:
            output["tier_corroborated"][unit_id] = _tier_score(3, specific_score)
        elif broad_pass:
            output["tier_corroborated"][unit_id] = _tier_score(2, best)
        elif body_pass:
            output["tier_corroborated"][unit_id] = _tier_score(1, body_score)
        else:
            output["tier_corroborated"][unit_id] = _tier_score(0, best)

        if strict_full_pass:
            output["tier_strict_full"][unit_id] = _tier_score(6, full)
        elif full_pass:
            output["tier_strict_full"][unit_id] = _tier_score(5, full)
        elif multiple_pass:
            output["tier_strict_full"][unit_id] = _tier_score(4, multiple_score)
        elif specific_pass:
            output["tier_strict_full"][unit_id] = _tier_score(3, specific_score)
        elif broad_pass:
            output["tier_strict_full"][unit_id] = _tier_score(2, best)
        elif body_pass:
            output["tier_strict_full"][unit_id] = _tier_score(1, body_score)
        else:
            output["tier_strict_full"][unit_id] = _tier_score(0, best)

        for threshold, strategy in (
            (0.20, "tier_full20_first"),
            (0.25, "tier_full25_first"),
            (0.30, "tier_full30_first"),
        ):
            if full >= threshold:
                output[strategy][unit_id] = _tier_score(5, full)
            elif multiple_pass:
                output[strategy][unit_id] = _tier_score(4, multiple_score)
            elif specific_pass:
                output[strategy][unit_id] = _tier_score(3, specific_score)
            elif broad_pass:
                output[strategy][unit_id] = _tier_score(2, best)
            elif body_pass:
                output[strategy][unit_id] = _tier_score(1, body_score)
            else:
                output[strategy][unit_id] = _tier_score(0, best)

        if full >= 0.25:
            output["tier_full25_body_before_single"][unit_id] = _tier_score(5, full)
        elif multiple_pass:
            output["tier_full25_body_before_single"][unit_id] = _tier_score(
                4, multiple_score
            )
        elif specific_pass:
            output["tier_full25_body_before_single"][unit_id] = _tier_score(
                3, specific_score
            )
        elif body_pass:
            output["tier_full25_body_before_single"][unit_id] = _tier_score(
                2, body_score
            )
        elif broad_pass:
            output["tier_full25_body_before_single"][unit_id] = _tier_score(1, best)
        else:
            output["tier_full25_body_before_single"][unit_id] = _tier_score(0, best)

        if full >= 0.25:
            output["tier_full25_corroborated"][unit_id] = _tier_score(6, full)
        elif corroborated_pass:
            output["tier_full25_corroborated"][unit_id] = _tier_score(
                5, max(best, body_score)
            )
        elif multiple_pass:
            output["tier_full25_corroborated"][unit_id] = _tier_score(
                4, multiple_score
            )
        elif specific_pass:
            output["tier_full25_corroborated"][unit_id] = _tier_score(
                3, specific_score
            )
        elif broad_pass:
            output["tier_full25_corroborated"][unit_id] = _tier_score(2, best)
        elif body_pass:
            output["tier_full25_corroborated"][unit_id] = _tier_score(1, body_score)
        else:
            output["tier_full25_corroborated"][unit_id] = _tier_score(0, best)

        # Preserve the hard filtering tier, then use the richer continuous
        # evidence score only to order notes within that tier.
        for tier_strategy, combined_strategy in (
            ("tier_full20_first", "tier_full20_all_signals"),
            ("tier_full25_corroborated", "tier_full25_all_signals"),
            ("tier_full30_first", "tier_full30_all_signals"),
        ):
            tier = int(output[tier_strategy][unit_id])
            output[combined_strategy][unit_id] = _tier_score(
                tier, output["all_signals"][unit_id]
            )

        within_scores = {
            "level_max": best,
            "full_path": full,
            "all_signals": output["all_signals"][unit_id],
        }
        for threshold in SYSTEMATIC_TIER_THRESHOLDS:
            for order in SYSTEMATIC_TIER_ORDERS:
                tier, native = _systematic_tier(
                    order=order,
                    full=full,
                    full_threshold=threshold,
                    multiple_pass=multiple_pass,
                    multiple_score=multiple_score,
                    specific_pass=specific_pass,
                    specific_score=specific_score,
                    broad_pass=broad_pass,
                    broad_score=best,
                    body_pass=body_pass,
                    body_score=body_score,
                    corroborated_pass=corroborated_pass,
                )
                for within in SYSTEMATIC_TIER_WITHIN:
                    within_score = (
                        native if within == "native" else within_scores[within]
                    )
                    strategy = systematic_tier_strategy_name(
                        threshold, order, within
                    )
                    output[strategy][unit_id] = _tier_score(tier, within_score)
    return output
