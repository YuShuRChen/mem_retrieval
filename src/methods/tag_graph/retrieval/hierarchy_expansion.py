"""Candidate expansion through structural relations between hierarchical tags."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Literal, Mapping, Sequence

from .tag_candidates import TagNode


HierarchyRelation = Literal[
    "parent_exact",
    "siblings",
    "parent_subtree",
    "descendants",
]


@dataclass(frozen=True)
class HierarchyExpansionConfig:
    """One benchmark-independent graph-relative expansion rule."""

    relation: HierarchyRelation
    hops: int = 1
    max_relation_units: int | None = None


@dataclass(frozen=True)
class HierarchyExpansionResult:
    """Units reached through graph relations and their source relations."""

    candidate_ids: frozenset[str]
    evidence: Mapping[str, frozenset[str]]
    traversed_node_ids: frozenset[str]
    skipped_node_ids: frozenset[str]


def _ancestor_id(node: TagNode, hops: int) -> str | None:
    parts = node.path.split("/")
    if hops < 1 or len(parts) <= hops:
        return None
    return f"{node.facet}:{'/'.join(parts[:-hops])}"


def _record_node(
    *,
    related: TagNode,
    label: str,
    candidate_ids: set[str],
    evidence: dict[str, set[str]],
    traversed: set[str],
    skipped: set[str],
    max_relation_units: int | None,
    use_descendants: bool,
) -> None:
    units = (
        related.descendant_session_ids
        if use_descendants
        else related.exact_session_ids
    )
    if max_relation_units is not None and len(units) > max_relation_units:
        skipped.add(related.node_id)
        return
    traversed.add(related.node_id)
    candidate_ids.update(units)
    for unit_id in units:
        evidence.setdefault(unit_id, set()).add(label)


def expand_tag_hierarchy(
    nodes: Sequence[TagNode],
    seed_node_ids: Iterable[str],
    *,
    config: HierarchyExpansionConfig,
) -> HierarchyExpansionResult:
    """Expand exact matched tags through one structural relation.

    The function knows only tag nodes and unit IDs. Candidate relevance and
    benchmark annotations are deliberately absent from its interface.
    """
    if config.hops < 1:
        raise ValueError("hops must be positive")
    if config.max_relation_units is not None and config.max_relation_units < 1:
        raise ValueError("max_relation_units must be positive or None")

    by_id = {node.node_id: node for node in nodes}
    seeds = tuple(by_id[node_id] for node_id in seed_node_ids if node_id in by_id)
    candidate_ids: set[str] = set()
    evidence: dict[str, set[str]] = {}
    traversed: set[str] = set()
    skipped: set[str] = set()

    for seed in seeds:
        if config.relation == "parent_exact":
            for hops in range(1, config.hops + 1):
                ancestor_id = _ancestor_id(seed, hops)
                ancestor = by_id.get(ancestor_id or "")
                if ancestor is not None:
                    _record_node(
                        related=ancestor,
                        label=f"parent_exact:{hops}",
                        candidate_ids=candidate_ids,
                        evidence=evidence,
                        traversed=traversed,
                        skipped=skipped,
                        max_relation_units=config.max_relation_units,
                        use_descendants=False,
                    )
            continue

        if config.relation == "parent_subtree":
            ancestor_id = _ancestor_id(seed, config.hops)
            ancestor = by_id.get(ancestor_id or "")
            if ancestor is not None:
                _record_node(
                    related=ancestor,
                    label=f"parent_subtree:{config.hops}",
                    candidate_ids=candidate_ids,
                    evidence=evidence,
                    traversed=traversed,
                    skipped=skipped,
                    max_relation_units=config.max_relation_units,
                    use_descendants=True,
                )
            continue

        if config.relation == "siblings":
            parent_id = _ancestor_id(seed, 1)
            if parent_id is None:
                continue
            parent = by_id.get(parent_id)
            if parent is None:
                continue
            prefix = f"{parent.path}/"
            for sibling in nodes:
                if (
                    sibling.facet == seed.facet
                    and sibling.depth == seed.depth
                    and sibling.path.startswith(prefix)
                    and sibling.node_id != seed.node_id
                ):
                    _record_node(
                        related=sibling,
                        label="sibling:1",
                        candidate_ids=candidate_ids,
                        evidence=evidence,
                        traversed=traversed,
                        skipped=skipped,
                        max_relation_units=config.max_relation_units,
                        use_descendants=True,
                    )
            continue

        if config.relation == "descendants":
            prefix = f"{seed.path}/"
            for descendant in nodes:
                if (
                    descendant.facet == seed.facet
                    and descendant.depth > seed.depth
                    and descendant.path.startswith(prefix)
                ):
                    _record_node(
                        related=descendant,
                        label=f"descendant:{descendant.depth - seed.depth}",
                        candidate_ids=candidate_ids,
                        evidence=evidence,
                        traversed=traversed,
                        skipped=skipped,
                        max_relation_units=config.max_relation_units,
                        use_descendants=False,
                    )
            continue

        raise ValueError(f"Unsupported hierarchy relation: {config.relation}")

    return HierarchyExpansionResult(
        candidate_ids=frozenset(candidate_ids),
        evidence={
            unit_id: frozenset(labels) for unit_id, labels in evidence.items()
        },
        traversed_node_ids=frozenset(traversed),
        skipped_node_ids=frozenset(skipped),
    )
