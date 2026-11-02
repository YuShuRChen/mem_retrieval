"""Deterministic similarity group construction for Pass-4 group resolution."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Mapping, Sequence

from src.methods.tag_graph.ingestion.canonical_reuse import (
    _is_valid_tag_syntax,
    canonicalize_tag_root,
    compare_canonical_tag_pair,
)
from src.methods.tag_graph.ingestion.errors import GroupResolutionError, StructuralResponseError
from src.methods.tag_graph.ingestion.validation import (
    ALLOWED_CATEGORIES,
    ASSISTANT_CONCEPT_TYPES,
    USER_CONCEPT_TYPES,
    validate_final_tag_path,
)

VALID_CONCEPT_TYPES = USER_CONCEPT_TYPES | ASSISTANT_CONCEPT_TYPES

GROUP_MATCH_THRESHOLD = 6_000
GROUP_MAX_CANDIDATES = 64
GROUP_MAX_PROPOSED_PATHS = 32
GROUP_MAX_EXISTING_PATHS = 32
GROUP_MAX_RENDERED_PROMPT_UTF8_BYTES = 32_768
GROUP_MAX_OUTPUT_TOKENS = 32_768
GROUP_MAX_TOTAL_CONTEXT_TOKEN_UPPER_BOUND = 65_536
GROUP_OUTPUT_TOKEN_FLOOR = 4_096
GROUP_MAX_REASON_JSON_UTF8_BYTES = 256
GROUP_SEMANTIC_SCHEMA_VERSION = "tag_resolution_group_v1"
# This outcome is intentionally distinct from ordinary ``exact_proposed``.
# It records that Pass 4 preserved a leaf because the comparison request could
# not fit the configured capacity, rather than because it was an ordinary
# deterministic agreement.
CAPACITY_RETAINED_PROPOSED = "capacity_retained_proposed"

ALLOWED_CATEGORIES = frozenset({"who", "what", "when", "where", "why", "extra"})


@dataclass(frozen=True)
class ProposedExistingMatch:
    proposed_tag: str
    score: int
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class ExistingGroupAlternative:
    tag: str
    matches: tuple[ProposedExistingMatch, ...]


@dataclass(frozen=True)
class TagResolutionGroup:
    group_key: str
    candidate_ids: tuple[str, ...]
    proposed_tags: tuple[str, ...]
    existing_alternatives: tuple[ExistingGroupAlternative, ...]
    deterministic_outcome: str | None
    existing_alternatives_omitted: int = 0


def _select_bounded_existing_alternatives(
    discovered: tuple[ExistingGroupAlternative, ...],
    *,
    comp_proposed_tags: Sequence[str],
) -> tuple[tuple[ExistingGroupAlternative, ...], int]:
    """Deterministically bound existing alternatives to GROUP_MAX_EXISTING_PATHS.

    `discovered` must already be sorted by (-best_score, tag). Every exact
    match (score 10_000) and the single best alternative for each proposed
    tag are always preserved; remaining capacity is filled in that same
    (-score, tag) order. Returns (selected_alternatives, omitted_count).
    """
    if len(discovered) <= GROUP_MAX_EXISTING_PATHS:
        return discovered, 0

    def _rank_key(alt: ExistingGroupAlternative) -> tuple[int, str]:
        return (-max(m.score for m in alt.matches), alt.tag)

    protected_tags: set[str] = set()

    for alt in discovered:
        if any(m.score == 10_000 for m in alt.matches):
            protected_tags.add(alt.tag)

    for p_tag in comp_proposed_tags:
        # Rank by that proposed tag's own match score, not the alt's overall
        # best score, so a tag's strength against one proposal can't crowd
        # out another proposal's genuine best alternative.
        candidates_for_tag = [
            (alt, m.score) for alt in discovered for m in alt.matches if m.proposed_tag == p_tag
        ]
        if candidates_for_tag:
            best_alt, _ = min(candidates_for_tag, key=lambda pair: (-pair[1], pair[0].tag))
            protected_tags.add(best_alt.tag)

    if len(protected_tags) > GROUP_MAX_EXISTING_PATHS:
        raise GroupResolutionError(
            f"Group requires {len(protected_tags)} existing alternatives to cover every "
            f"exact match and proposed tag, exceeding limit {GROUP_MAX_EXISTING_PATHS}"
        )

    protected_alts = [alt for alt in discovered if alt.tag in protected_tags]
    remaining_alts = [alt for alt in discovered if alt.tag not in protected_tags]
    fill_slots = GROUP_MAX_EXISTING_PATHS - len(protected_alts)

    selected = protected_alts + remaining_alts[:fill_slots]
    selected.sort(key=_rank_key)
    return tuple(selected), len(discovered) - len(selected)


def build_tag_resolution_groups(
    *,
    proposed_mappings: Sequence[Mapping[str, object]],
    current_tags: Sequence[str],
) -> tuple[TagResolutionGroup, ...]:
    """Build disjoint connected similarity groups from Pass-3 enriched mappings and current ontology."""
    if not proposed_mappings:
        return ()

    seen_candidate_ids: set[str] = set()
    validated_entries: list[dict[str, str]] = []

    for entry in proposed_mappings:
        if not isinstance(entry, Mapping):
            raise GroupResolutionError("Proposed mapping item must be a mapping")

        keys = set(entry.keys())
        REQUIRED_FIVE_KEYS = {"candidate_id", "candidate_content", "candidate_type", "category", "tag"}
        if keys != REQUIRED_FIVE_KEYS:
            raise GroupResolutionError(
                f"Proposed mapping item must contain exactly the 5 keys {REQUIRED_FIVE_KEYS!r}, got {keys!r}"
            )

        c_id = entry["candidate_id"]
        c_content = entry["candidate_content"]
        c_type = entry["candidate_type"]
        category = entry["category"]
        tag = entry["tag"]

        if type(c_id) is not str or not c_id or c_id != c_id.strip():
            raise GroupResolutionError(f"Invalid candidate_id: {c_id!r}")

        if c_id in seen_candidate_ids:
            raise GroupResolutionError(f"Duplicate candidate_id in proposed_mappings: {c_id!r}")
        seen_candidate_ids.add(c_id)

        if type(c_content) is not str or not c_content or c_content != c_content.strip():
            raise GroupResolutionError(f"Invalid candidate_content: {c_content!r}")

        if type(c_type) is not str or c_type not in VALID_CONCEPT_TYPES:
            raise GroupResolutionError(f"Invalid candidate_type: {c_type!r}. Must be one of {VALID_CONCEPT_TYPES!r}")

        if type(category) is not str or category not in ALLOWED_CATEGORIES:
            raise GroupResolutionError(f"Invalid category: {category!r}")

        if type(tag) is not str or not tag or tag != tag.strip():
            raise GroupResolutionError(f"Invalid tag: {tag!r}")

        if not _is_valid_tag_syntax(tag):
            raise GroupResolutionError(f"Malformed tag syntax: {tag!r}")

        canon_tag, root_rewritten = canonicalize_tag_root(tag)
        if canon_tag != tag:
            raise GroupResolutionError(
                f"Proposed tag {tag!r} must already equal its canonicalized form {canon_tag!r}"
            )

        validated_entries.append({
            "candidate_id": c_id,
            "candidate_content": c_content,
            "candidate_type": c_type,
            "category": category,
            "tag": tag,
        })

    # Clean and canonicalize current_tags
    canonical_current: list[str] = []
    seen_current: set[str] = set()
    for t in current_tags:
        if not t or not isinstance(t, str) or t.startswith("preference/") or t.startswith("alias:"):
            continue
        if not _is_valid_tag_syntax(t):
            continue
        canon_t, _ = canonicalize_tag_root(t)
        try:
            validate_final_tag_path(canon_t)
        except StructuralResponseError:
            # Root-only ontology headings cannot be persisted as final paths.
            continue
        if _is_valid_tag_syntax(canon_t) and canon_t not in seen_current:
            seen_current.add(canon_t)
            canonical_current.append(canon_t)

    candidate_positions = {entry["candidate_id"]: i for i, entry in enumerate(validated_entries)}

    proposed_buckets: dict[str, list[dict[str, str]]] = {}
    proposed_tags_in_order: list[str] = []
    for entry in validated_entries:
        p_tag = entry["tag"]
        if p_tag not in proposed_buckets:
            proposed_buckets[p_tag] = []
            proposed_tags_in_order.append(p_tag)
        proposed_buckets[p_tag].append(entry)

    n_buckets = len(proposed_tags_in_order)
    adj: list[set[int]] = [set() for _ in range(n_buckets)]

    # 1. Proposed-to-proposed strong edges
    for i in range(n_buckets):
        p1 = proposed_tags_in_order[i]
        for j in range(i + 1, n_buckets):
            p2 = proposed_tags_in_order[j]
            match = compare_canonical_tag_pair(p1, p2)
            if match is not None and match.score >= GROUP_MATCH_THRESHOLD:
                adj[i].add(j)
                adj[j].add(i)

    # 2. Existing-to-proposed strong edges
    existing_edges: list[tuple[str, int, int, tuple[str, ...]]] = []

    for e_tag in canonical_current:
        matched_buckets: set[int] = set()
        for i, p_tag in enumerate(proposed_tags_in_order):
            match = compare_canonical_tag_pair(p_tag, e_tag)
            if match is not None and match.score >= GROUP_MATCH_THRESHOLD:
                matched_buckets.add(i)
                existing_edges.append((e_tag, i, match.score, match.reasons))
        b_list = list(matched_buckets)
        for b1_idx in range(len(b_list)):
            for b2_idx in range(b1_idx + 1, len(b_list)):
                idx1, idx2 = b_list[b1_idx], b_list[b2_idx]
                adj[idx1].add(idx2)
                adj[idx2].add(idx1)

    # Disjoint connected components of proposed buckets
    visited: set[int] = set()
    components: list[list[int]] = []

    for i in range(n_buckets):
        if i not in visited:
            comp: list[int] = []
            queue = [i]
            visited.add(i)
            while queue:
                curr = queue.pop(0)
                comp.append(curr)
                for neighbor in adj[curr]:
                    if neighbor not in visited:
                        visited.add(neighbor)
                        queue.append(neighbor)
            components.append(comp)

    groups: list[TagResolutionGroup] = []

    for comp in components:
        comp_proposed_tags = sorted(
            [proposed_tags_in_order[b_idx] for b_idx in comp],
            key=lambda t: candidate_positions[proposed_buckets[t][0]["candidate_id"]],
        )

        comp_candidate_entries: list[dict[str, str]] = []
        for p_tag in comp_proposed_tags:
            comp_candidate_entries.extend(proposed_buckets[p_tag])
        comp_candidate_entries.sort(key=lambda e: candidate_positions[e["candidate_id"]])

        comp_candidate_ids = tuple(e["candidate_id"] for e in comp_candidate_entries)

        # A connected component can grow through transitive similarity until a
        # single resolution prompt would exceed its safe contract. Retrying
        # that unchanged component cannot help. Preserve every proposed leaf
        # instead: partition by proposed tag and retain each tag without an
        # LLM comparison. This intentionally gives up optional reuse only for
        # an oversized component; it never merges or drops memories.
        if (
            len(comp_candidate_ids) > GROUP_MAX_CANDIDATES
            or len(comp_proposed_tags) > GROUP_MAX_PROPOSED_PATHS
        ):
            groups.extend(
                deterministic_retention_groups(
                    candidate_ids=comp_candidate_ids,
                    proposed_mappings=validated_entries,
                )
            )
            continue

        comp_bucket_indices = set(comp)
        existing_matches_by_tag: dict[str, list[ProposedExistingMatch]] = {}

        for e_tag, b_idx, score, reasons in existing_edges:
            if b_idx in comp_bucket_indices:
                p_tag = proposed_tags_in_order[b_idx]
                if e_tag not in existing_matches_by_tag:
                    existing_matches_by_tag[e_tag] = []
                existing_matches_by_tag[e_tag].append(
                    ProposedExistingMatch(proposed_tag=p_tag, score=score, reasons=reasons)
                )

        existing_alts: list[ExistingGroupAlternative] = []
        p_order_map = {pt: idx for idx, pt in enumerate(comp_proposed_tags)}

        for e_tag, match_list in existing_matches_by_tag.items():
            sorted_matches = sorted(match_list, key=lambda m: p_order_map.get(m.proposed_tag, 999))
            existing_alts.append(
                ExistingGroupAlternative(tag=e_tag, matches=tuple(sorted_matches))
            )

        existing_alts.sort(key=lambda alt: (-max(m.score for m in alt.matches), alt.tag))
        comp_existing_alts_all = tuple(existing_alts)

        deterministic_outcome: str | None = None

        if len(comp_proposed_tags) == 1 and len(comp_existing_alts_all) == 0:
            if len(comp_candidate_ids) == 1:
                deterministic_outcome = "isolated_new"
            else:
                deterministic_outcome = "exact_proposed"
        elif len(comp_proposed_tags) == 1 and len(comp_existing_alts_all) == 1:
            p_single = comp_proposed_tags[0]
            e_single_alt = comp_existing_alts_all[0]
            if (
                e_single_alt.tag == p_single
                and len(e_single_alt.matches) == 1
                and e_single_alt.matches[0].score == 10_000
            ):
                deterministic_outcome = "exact_existing"

        comp_existing_alts, omitted_count = _select_bounded_existing_alternatives(
            comp_existing_alts_all,
            comp_proposed_tags=comp_proposed_tags,
        )

        temp_group = TagResolutionGroup(
            group_key="",
            candidate_ids=comp_candidate_ids,
            proposed_tags=tuple(comp_proposed_tags),
            existing_alternatives=comp_existing_alts,
            deterministic_outcome=deterministic_outcome,
        )
        group_key = compute_group_key(temp_group, validated_entries)

        groups.append(
            TagResolutionGroup(
                group_key=group_key,
                candidate_ids=comp_candidate_ids,
                proposed_tags=tuple(comp_proposed_tags),
                existing_alternatives=comp_existing_alts,
                deterministic_outcome=deterministic_outcome,
                existing_alternatives_omitted=omitted_count,
            )
        )

    groups.sort(key=lambda g: candidate_positions[g.candidate_ids[0]])
    return tuple(groups)


def deterministic_retention_groups(
    *,
    candidate_ids: Sequence[str],
    proposed_mappings: Sequence[Mapping[str, object]],
    deterministic_outcome: str = CAPACITY_RETAINED_PROPOSED,
) -> tuple[TagResolutionGroup, ...]:
    """Partition a valid component into per-proposed-tag retention groups.

    This is the lossless fallback for a group that cannot safely be submitted
    to Pass 4. It deliberately preserves each proposed path rather than
    guessing a merge without a model comparison. Its distinct outcome makes
    the recovery visible in decision-audit provenance.
    """

    proposed_by_id = {
        mapping.get("candidate_id"): mapping
        for mapping in proposed_mappings
        if isinstance(mapping, Mapping)
        and isinstance(mapping.get("candidate_id"), str)
    }
    buckets: dict[str, list[str]] = {}
    for candidate_id in candidate_ids:
        mapping = proposed_by_id.get(candidate_id)
        if mapping is None:
            raise GroupResolutionError(
                f"Candidate ID {candidate_id!r} missing from proposed_mappings"
            )
        tag = mapping.get("tag")
        if not isinstance(tag, str) or not tag:
            raise GroupResolutionError(
                f"Candidate ID {candidate_id!r} has no valid proposed tag"
            )
        buckets.setdefault(tag, []).append(candidate_id)

    groups: list[TagResolutionGroup] = []
    for tag, ids in buckets.items():
        fallback_group = TagResolutionGroup(
            group_key="",
            candidate_ids=tuple(ids),
            proposed_tags=(tag,),
            existing_alternatives=(),
            deterministic_outcome=deterministic_outcome,
        )
        groups.append(
            TagResolutionGroup(
                group_key=compute_group_key(fallback_group, proposed_mappings),
                candidate_ids=fallback_group.candidate_ids,
                proposed_tags=fallback_group.proposed_tags,
                existing_alternatives=fallback_group.existing_alternatives,
                deterministic_outcome=fallback_group.deterministic_outcome,
            )
        )
    return tuple(groups)


def compute_group_key(
    group: TagResolutionGroup,
    proposed_mappings: Sequence[Mapping[str, object]],
) -> str:
    """Recompute the canonical 64-char SHA256 semantic group key from group and proposed mappings."""
    prop_map = {
        m["candidate_id"]: m
        for m in proposed_mappings
        if isinstance(m, Mapping) and "candidate_id" in m
    }
    candidates_list = []
    for c_id in group.candidate_ids:
        if c_id not in prop_map:
            raise GroupResolutionError(f"Candidate ID {c_id!r} missing from proposed_mappings")
        m = prop_map[c_id]
        candidates_list.append({
            "candidate_content": m.get("candidate_content", ""),
            "candidate_id": c_id,
            "candidate_type": m.get("candidate_type", ""),
            "category": m.get("category", ""),
            "tag": m.get("tag", ""),
        })

    payload = {
        "candidates": candidates_list,
        "deterministic_outcome": group.deterministic_outcome,
        "existing_alternatives": [
            {
                "matches": [
                    {
                        "proposed_tag": match.proposed_tag,
                        "reasons": list(match.reasons),
                        "score": match.score,
                    }
                    for match in alt.matches
                ],
                "tag": alt.tag,
            }
            for alt in group.existing_alternatives
        ],
        "proposed_tags": list(group.proposed_tags),
        "schema_version": GROUP_SEMANTIC_SCHEMA_VERSION,
    }
    canon_bytes = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(canon_bytes).hexdigest()


def verify_group_key(
    group: TagResolutionGroup,
    proposed_mappings: Sequence[Mapping[str, object]],
) -> None:
    """Verify group.group_key matches recomputed key and deterministic_outcome is valid."""
    ALLOWED_DETERMINISTIC_OUTCOMES = {
        None,
        "exact_existing",
        "exact_proposed",
        "isolated_new",
        CAPACITY_RETAINED_PROPOSED,
    }
    if group.deterministic_outcome not in ALLOWED_DETERMINISTIC_OUTCOMES:
        raise GroupResolutionError(
            f"Invalid deterministic_outcome: {group.deterministic_outcome!r}. Must be one of {ALLOWED_DETERMINISTIC_OUTCOMES!r}"
        )

    recomputed = compute_group_key(group, proposed_mappings)
    if recomputed != group.group_key:
        raise GroupResolutionError(
            f"Group key mismatch for group: stored {group.group_key!r} != recomputed {recomputed!r}"
        )
