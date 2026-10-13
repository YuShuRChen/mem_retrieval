"""Reusable query-to-tag matching strategies without benchmark gold labels."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal, Mapping, Protocol, Sequence

from nltk.corpus import wordnet

from src.methods.tag_graph.token_comparison import (
    GENERIC_ROOT_TOKENS,
    comparison_tokens,
    comparison_tokens_with_rules,
)

from .filtering import filter_tokens
from .tag_candidates import (
    RankedTagCandidate,
    TagCandidateStrategy,
    TagNode,
    rank_tag_candidates,
)


LevelAggregation = Literal["sum", "best"]
RAW_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


class TaggedUnit(Protocol):
    unit_id: str
    tag_text: str


@dataclass(frozen=True)
class TagNormalizationConfig:
    """Rules used to normalize query words before tag overlap matching."""

    name: str
    remove_stopwords: bool
    plurals: bool = False
    progressive_verbs: bool = False
    lexical_families: bool = False


TAG_NORMALIZATION_CONFIGS: Mapping[str, TagNormalizationConfig] = {
    "surface_all_words": TagNormalizationConfig(
        "surface_all_words", remove_stopwords=False
    ),
    "exact": TagNormalizationConfig("exact", remove_stopwords=True),
    "plural": TagNormalizationConfig(
        "plural", remove_stopwords=True, plurals=True
    ),
    "verb": TagNormalizationConfig(
        "verb", remove_stopwords=True, progressive_verbs=True
    ),
    "morphological": TagNormalizationConfig(
        "morphological",
        remove_stopwords=True,
        plurals=True,
        progressive_verbs=True,
    ),
    "shared_families": TagNormalizationConfig(
        "shared_families",
        remove_stopwords=True,
        plurals=True,
        progressive_verbs=True,
        lexical_families=True,
    ),
}


def _base_tokens(
    text: str,
    config: TagNormalizationConfig,
) -> frozenset[str]:
    if config.remove_stopwords:
        return filter_tokens(text)
    return frozenset(RAW_TOKEN_PATTERN.findall(text.casefold()))


def _forms(token: str, config: TagNormalizationConfig) -> frozenset[str]:
    return comparison_tokens_with_rules(
        token,
        plurals=config.plurals,
        progressive_verbs=config.progressive_verbs,
        lexical_families=config.lexical_families,
    )


def _expanded_tokens(
    text: str,
    config: TagNormalizationConfig,
) -> frozenset[str]:
    return frozenset(
        form
        for token in _base_tokens(text, config)
        for form in _forms(token, config)
    )


def match_tagged_units(
    query: str,
    units: Sequence[TaggedUnit],
    *,
    config: TagNormalizationConfig,
    min_overlap: int = 1,
) -> tuple[frozenset[str], Mapping[str, frozenset[str]]]:
    """Return unordered units with enough normalized query-to-tag overlap."""
    if min_overlap < 1:
        raise ValueError("min_overlap must be positive")
    query_tokens = _base_tokens(query, config)
    if not query_tokens:
        return frozenset(unit.unit_id for unit in units), {}

    matches: dict[str, frozenset[str]] = {}
    kept = set()
    for unit in units:
        candidate_forms = _expanded_tokens(unit.tag_text, config)
        terms = frozenset(
            token
            for token in query_tokens
            if _forms(token, config) & candidate_forms
        )
        if len(terms) >= min_overlap:
            kept.add(unit.unit_id)
            matches[unit.unit_id] = terms
    return frozenset(kept), matches


@dataclass(frozen=True)
class TagMatchingConfig:
    """One benchmark-independent query-to-tag matching configuration."""

    name: str
    strategy: TagCandidateStrategy
    depth: int | None = None
    diverse: bool = False
    wordnet_expansion: bool = False
    hybrid_wordnet: bool = False
    level_aggregation: LevelAggregation | None = None


TAG_MATCHING_CONFIGS: Mapping[str, TagMatchingConfig] = {
    "full_path": TagMatchingConfig("full_path", "full_path"),
    "leaf_level_sum": TagMatchingConfig(
        "leaf_level_sum", "full_path", level_aggregation="sum"
    ),
    "leaf_level_best": TagMatchingConfig(
        "leaf_level_best", "full_path", level_aggregation="best"
    ),
    "level_1": TagMatchingConfig("level_1", "fixed_depth", depth=1),
    "level_2": TagMatchingConfig("level_2", "fixed_depth", depth=2),
    "level_3": TagMatchingConfig("level_3", "fixed_depth", depth=3),
    "level_4": TagMatchingConfig("level_4", "fixed_depth", depth=4),
    "deepest_backoff": TagMatchingConfig("deepest_backoff", "deepest_backoff"),
    "mixed_levels": TagMatchingConfig("mixed_levels", "mixed"),
    "idf_specificity": TagMatchingConfig("idf_specificity", "specificity"),
    "idf_specificity_diverse": TagMatchingConfig(
        "idf_specificity_diverse", "specificity", diverse=True
    ),
    "wordnet_specificity": TagMatchingConfig(
        "wordnet_specificity", "specificity", wordnet_expansion=True
    ),
    "wordnet_specificity_diverse": TagMatchingConfig(
        "wordnet_specificity_diverse",
        "specificity",
        diverse=True,
        wordnet_expansion=True,
    ),
    "hybrid_specificity": TagMatchingConfig(
        "hybrid_specificity", "specificity", hybrid_wordnet=True
    ),
    "hybrid_specificity_diverse": TagMatchingConfig(
        "hybrid_specificity_diverse",
        "specificity",
        diverse=True,
        hybrid_wordnet=True,
    ),
}


@lru_cache(maxsize=4096)
def wordnet_synonyms(token: str) -> tuple[str, ...]:
    """Return a bounded, deterministic set of single-word synonyms."""
    synonyms = set()
    try:
        synsets = wordnet.synsets(token)[:3]
    except LookupError as exc:
        raise RuntimeError(
            "The WordNet corpus is required for semantic tag matching"
        ) from exc
    for synset in synsets:
        for lemma in synset.lemmas():
            value = lemma.name().casefold()
            if "_" not in value and "-" not in value and len(value) > 1:
                synonyms.add(value)
    synonyms.discard(token.casefold())
    return tuple(sorted(synonyms)[:8])


def expand_query_with_wordnet(query: str) -> str:
    """Append conservative WordNet aliases without replacing the query."""
    aliases = {
        alias
        for token in filter_tokens(query)
        for alias in wordnet_synonyms(token)
    }
    return query if not aliases else f"{query} {' '.join(sorted(aliases))}"


def diversify_ranked_tags(
    ranked: Sequence[RankedTagCandidate],
    *,
    limit: int,
) -> tuple[RankedTagCandidate, ...]:
    """Prefer distinct tag branches, then backfill from repeated branches."""
    selected: list[RankedTagCandidate] = []
    selected_ids: set[str] = set()
    branches: set[str] = set()
    for candidate in ranked:
        if candidate.node.branch in branches:
            continue
        selected.append(candidate)
        selected_ids.add(candidate.node.node_id)
        branches.add(candidate.node.branch)
        if len(selected) == limit:
            return tuple(selected)
    for candidate in ranked:
        if candidate.node.node_id in selected_ids:
            continue
        selected.append(candidate)
        if len(selected) == limit:
            break
    return tuple(selected)


def rank_leaf_level_matches(
    query: str,
    nodes: Sequence[TagNode],
    *,
    aggregation: LevelAggregation,
    limit: int,
) -> tuple[RankedTagCandidate, ...]:
    """Score complete tags from component-level matches, then reach exact units."""
    if aggregation not in {"sum", "best"}:
        raise ValueError(f"Unsupported level aggregation: {aggregation}")
    query_forms = {
        word: (comparison_tokens(word) - GENERIC_ROOT_TOKENS) | {word}
        for word in filter_tokens(query)
    }
    if not query_forms:
        return ()
    leaf_nodes = tuple(node for node in nodes if node.exact_session_ids)
    level_tokens = {
        node.node_id: tuple(
            comparison_tokens(component.replace("_", " ")) - GENERIC_ROOT_TOKENS
            for component in node.path.split("/")
        )
        for node in leaf_nodes
    }
    level_matches = {
        node.node_id: tuple(
            frozenset(
                word
                for word, forms in query_forms.items()
                if forms & component_tokens
            )
            for component_tokens in level_tokens[node.node_id]
        )
        for node in leaf_nodes
    }
    eligible = tuple(
        node for node in leaf_nodes if any(level_matches[node.node_id])
    )
    if not eligible:
        return ()
    term_frequency = {
        word: sum(
            any(word in matched for matched in level_matches[node.node_id])
            for node in eligible
        )
        for word in query_forms
    }
    term_weight = {
        word: math.log((len(eligible) + 1) / (frequency + 1)) + 1
        for word, frequency in term_frequency.items()
    }
    ranked = []
    for node in eligible:
        scores = tuple(
            sum(term_weight[word] for word in matched)
            / math.sqrt(max(1, len(component_tokens)))
            for matched, component_tokens in zip(
                level_matches[node.node_id], level_tokens[node.node_id]
            )
        )
        score = sum(scores) if aggregation == "sum" else max(scores)
        matched_terms = frozenset().union(*level_matches[node.node_id])
        ranked.append(
            RankedTagCandidate(
                node=node,
                score=score,
                matched_query_terms=matched_terms,
                session_ids=node.exact_session_ids,
            )
        )
    ranked.sort(
        key=lambda candidate: (
            -candidate.score,
            -len(candidate.matched_query_terms),
            len(candidate.session_ids),
            -candidate.node.depth,
            candidate.node.node_id,
        )
    )
    return tuple(ranked[:limit])


def rank_tag_matches(
    query: str,
    nodes: Sequence[TagNode],
    *,
    config: TagMatchingConfig,
    limit: int,
) -> tuple[RankedTagCandidate, ...]:
    """Rank tags using one reusable lexical, semantic, or hybrid configuration."""
    if config.level_aggregation is not None:
        return rank_leaf_level_matches(
            query,
            nodes,
            aggregation=config.level_aggregation,
            limit=limit,
        )
    if not config.hybrid_wordnet:
        match_query = (
            expand_query_with_wordnet(query)
            if config.wordnet_expansion
            else query
        )
        return rank_tag_candidates(
            match_query,
            nodes,
            strategy=config.strategy,
            depth=config.depth,
            limit=limit,
            diverse=config.diverse,
        )

    lexical = rank_tag_candidates(
        query,
        nodes,
        strategy=config.strategy,
        depth=config.depth,
        limit=limit,
        diverse=False,
    )
    semantic = rank_tag_candidates(
        expand_query_with_wordnet(query),
        nodes,
        strategy=config.strategy,
        depth=config.depth,
        limit=limit,
        diverse=False,
    )
    by_id: dict[str, RankedTagCandidate] = {}
    reciprocal_scores: dict[str, float] = defaultdict(float)
    matched_terms: dict[str, set[str]] = defaultdict(set)
    for ranking in (lexical, semantic):
        for rank, candidate in enumerate(ranking, start=1):
            node_id = candidate.node.node_id
            by_id[node_id] = candidate
            reciprocal_scores[node_id] += 1.0 / (60 + rank)
            matched_terms[node_id].update(candidate.matched_query_terms)
    combined = [
        RankedTagCandidate(
            node=candidate.node,
            score=reciprocal_scores[node_id],
            matched_query_terms=frozenset(matched_terms[node_id]),
            session_ids=candidate.session_ids,
        )
        for node_id, candidate in by_id.items()
    ]
    combined.sort(
        key=lambda candidate: (
            -candidate.score,
            -len(candidate.matched_query_terms),
            len(candidate.session_ids),
            -candidate.node.depth,
            candidate.node.node_id,
        )
    )
    if config.diverse:
        return diversify_ranked_tags(combined, limit=limit)
    return tuple(combined[:limit])
