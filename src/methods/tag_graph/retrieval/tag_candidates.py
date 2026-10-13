"""Query-to-tag candidate retrieval over hierarchical TagGraph paths."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Literal

from src.methods.tag_graph.token_comparison import GENERIC_ROOT_TOKENS, comparison_tokens

from .filtering import SessionFeatures, filter_tokens


TagCandidateStrategy = Literal[
    "fixed_depth", "full_path", "deepest_backoff", "mixed", "specificity",
]


@dataclass(frozen=True)
class TagNode:
    """One faceted tag prefix and the sessions below or exactly on it."""

    node_id: str
    facet: str
    path: str
    depth: int
    tokens: frozenset[str]
    exact_session_ids: frozenset[str]
    descendant_session_ids: frozenset[str]

    @property
    def branch(self) -> str:
        """Return the facet plus the first two path components."""
        parts = self.path.split("/")
        return f"{self.facet}:{'/'.join(parts[:2])}"


@dataclass(frozen=True)
class RankedTagCandidate:
    node: TagNode
    score: float
    matched_query_terms: frozenset[str]
    session_ids: frozenset[str]


def build_tag_nodes(sessions: Iterable[SessionFeatures]) -> tuple[TagNode, ...]:
    """Build unique prefix nodes while retaining exact and descendant links."""
    exact: dict[str, set[str]] = defaultdict(set)
    descendants: dict[str, set[str]] = defaultdict(set)
    identity: dict[str, tuple[str, str, int]] = {}
    for session in sessions:
        for faceted_path in session.faceted_tag_paths:
            facet, separator, path = faceted_path.partition(":")
            if not separator or not path or path == "n/a":
                continue
            parts = tuple(part for part in path.split("/") if part)
            if not parts:
                continue
            for depth in range(1, len(parts) + 1):
                prefix = "/".join(parts[:depth])
                node_id = f"{facet}:{prefix}"
                identity[node_id] = (facet, prefix, depth)
                descendants[node_id].add(session.session_id)
            exact[f"{facet}:{path}"].add(session.session_id)

    return tuple(
        TagNode(
            node_id=node_id,
            facet=facet,
            path=path,
            depth=depth,
            tokens=comparison_tokens(path.replace("/", " ").replace("_", " ")),
            exact_session_ids=frozenset(exact[node_id]),
            descendant_session_ids=frozenset(descendants[node_id]),
        )
        for node_id, (facet, path, depth) in sorted(identity.items())
    )


def _query_forms(query: str) -> dict[str, frozenset[str]]:
    return {
        word: (comparison_tokens(word) - GENERIC_ROOT_TOKENS) | {word}
        for word in filter_tokens(query)
    }


def _query_facets(query: str) -> frozenset[str]:
    """Preserve the Experiment 2 facet bonus used by tag scoring."""
    words = frozenset(re.findall(r"[a-z]+", query.casefold()))
    facets = words & {"who", "when", "where", "why"}
    if words & {"what", "which", "how"}:
        facets = facets | {"what"}
    return facets


def _eligible_nodes(
    nodes: tuple[TagNode, ...],
    *,
    strategy: TagCandidateStrategy,
    depth: int | None,
    matches: dict[str, frozenset[str]],
    query_term_count: int,
) -> tuple[TagNode, ...]:
    positive = tuple(node for node in nodes if matches[node.node_id])
    if strategy == "fixed_depth":
        if depth is None or depth < 1:
            raise ValueError("fixed_depth strategy requires a positive depth")
        return tuple(node for node in positive if node.depth == depth)
    if depth is not None:
        raise ValueError(f"depth is only valid for fixed_depth, not {strategy}")
    if strategy == "full_path":
        return tuple(node for node in positive if node.exact_session_ids)
    if strategy == "deepest_backoff":
        if not positive:
            return ()
        required = min(2, query_term_count)
        confident = tuple(
            node for node in positive if len(matches[node.node_id]) >= required
        )
        if confident:
            chosen_depth = max(node.depth for node in confident)
            return tuple(node for node in confident if node.depth == chosen_depth)
        depth_two = tuple(node for node in positive if node.depth == 2)
        return depth_two or tuple(node for node in positive if node.depth == 1)
    if strategy in ("mixed", "specificity"):
        return positive
    raise ValueError(f"Unsupported tag candidate strategy: {strategy}")


def rank_tag_candidates(
    query: str,
    nodes: Iterable[TagNode],
    *,
    strategy: TagCandidateStrategy,
    limit: int,
    depth: int | None = None,
    diverse: bool = False,
) -> tuple[RankedTagCandidate, ...]:
    """Rank positive tag nodes without using session relevance labels."""
    if limit < 1:
        raise ValueError("limit must be positive")
    node_tuple = tuple(nodes)
    forms = _query_forms(query)
    if not forms:
        return ()
    matches = {
        node.node_id: frozenset(
            word for word, word_forms in forms.items() if word_forms & node.tokens
        )
        for node in node_tuple
    }
    eligible = _eligible_nodes(
        node_tuple,
        strategy=strategy,
        depth=depth,
        matches=matches,
        query_term_count=len(forms),
    )
    if not eligible:
        return ()

    term_frequency = {
        word: sum(word in matches[node.node_id] for node in eligible)
        for word in forms
    }
    facets = _query_facets(query)
    maximum_depth = max(node.depth for node in node_tuple)
    scored = []
    for node in eligible:
        matched = matches[node.node_id]
        lexical = sum(
            math.log((len(eligible) + 1) / (term_frequency[word] + 1)) + 1
            for word in matched
        )
        score = lexical
        if strategy == "specificity":
            score += 0.10 * node.depth / maximum_depth
            score -= 0.10 * math.log1p(len(node.descendant_session_ids))
            if node.facet in facets:
                score += 0.10
        session_ids = (
            node.exact_session_ids
            if strategy == "full_path" else node.descendant_session_ids
        )
        scored.append(RankedTagCandidate(node, score, matched, session_ids))
    ranked = sorted(
        scored,
        key=lambda item: (
            -len(item.matched_query_terms), -item.score,
            len(item.session_ids), -item.node.depth, item.node.node_id,
        ),
    )
    if not diverse:
        return tuple(ranked[:limit])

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


def candidate_sessions(candidates: Iterable[RankedTagCandidate]) -> frozenset[str]:
    """Union the sessions reached by selected candidate tags."""
    return frozenset(
        session_id
        for candidate in candidates
        for session_id in candidate.session_ids
    )
