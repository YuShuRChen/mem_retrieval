"""Deterministic surface alias derivation from ingestion candidates and Pass 4 mappings."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Dict, List, Set

from src.methods.tag_graph.ontology import normalize_alias


ALLOWED_ALIAS_CANDIDATE_TYPES: Set[str] = {
    "entity",
    "reference",
    "location",
    "product",
    "software",
    "organization",
    "person",
}

PRONOUNS_AND_VAGUE_DEMONSTRATIVES: Set[str] = {
    "it", "this", "that", "these", "those", "they", "them", "he", "she",
    "him", "her", "me", "myself", "we", "us", "you", "mine", "yours",
    "his", "hers", "ours", "theirs", "someone", "anyone", "something",
}

GENERIC_DETERMINER_NOUN_RE = re.compile(
    r'^(the|a|an|this|that|these|those|my|our|your|his|her|their|some|three|two|four|five|several|many)\s+'
    r'(company|organization|place|person|doctor|friend|store|user|assistant|house|houses|item|items|thing|things|detail|details)$',
    re.IGNORECASE,
)


def is_valid_surface_alias(surface: str, canonical_tag: str) -> bool:
    """Validates if a surface string is a suitable alias for a canonical tag."""
    if not surface or not isinstance(surface, str):
        return False

    cleaned = surface.strip()
    if not cleaned:
        return False

    # Reject raw canonical tag or exact normalized leaf
    canonical_leaf = canonical_tag.split("/")[-1] if "/" in canonical_tag else canonical_tag
    if cleaned == canonical_tag or cleaned == canonical_leaf:
        return False

    # Length boundaries: reject single chars or pure numbers
    if len(cleaned) < 2:
        return False
    if cleaned.isdigit():
        return False

    # Reject sentence-like text (length, punctuation, active sentence structure)
    words = cleaned.split()
    if len(words) > 5:
        return False
    if any(char in cleaned for char in (".", "!", "?", ";")):
        return False

    lower = cleaned.lower()

    # Reject pronouns and vague demonstratives
    if lower in PRONOUNS_AND_VAGUE_DEMONSTRATIVES:
        return False

    # Reject generic determiner + noun phrases ("the company", "this place", etc.)
    if GENERIC_DETERMINER_NOUN_RE.match(lower):
        return False

    return True


def candidate_aliases(
    candidate: Mapping,
    canonical_tag: str,
) -> List[str]:
    """Derives valid surface alias strings for a single candidate and canonical tag."""
    cand_type = str(candidate.get("type", "")).strip().lower()
    if cand_type not in ALLOWED_ALIAS_CANDIDATE_TYPES:
        return []

    evidence = candidate.get("evidence")
    if isinstance(evidence, str) and is_valid_surface_alias(evidence.strip(), canonical_tag):
        return [evidence.strip()]

    content = candidate.get("content")
    if isinstance(content, str) and is_valid_surface_alias(content.strip(), canonical_tag):
        return [content.strip()]

    return []


def derive_turn_aliases(
    retained_mappings: Iterable[Mapping],
    candidates: Iterable[Mapping],
) -> Dict[str, List[str]]:
    """Deterministically derives surface aliases for canonical tags from ingestion candidates."""
    candidates_by_id = {
        str(cand.get("id", "")).strip(): cand
        for cand in candidates
        if isinstance(cand, Mapping) and cand.get("id")
    }

    aliases_by_tag: Dict[str, List[str]] = {}
    seen_by_tag: Dict[str, Set[str]] = {}

    for mapping in retained_mappings:
        if not isinstance(mapping, Mapping):
            continue
        tag = mapping.get("tag")
        if not isinstance(tag, str) or not tag.strip():
            continue
        canonical_tag = tag.strip()

        candidate_ids = mapping.get("candidate_ids", [])
        if not isinstance(candidate_ids, list):
            continue

        for cid in candidate_ids:
            cand = candidates_by_id.get(str(cid).strip())
            if not cand:
                continue

            cand_aliases = candidate_aliases(cand, canonical_tag)
            for alias_str in cand_aliases:
                norm = normalize_alias(alias_str)
                tag_seen = seen_by_tag.setdefault(canonical_tag, set())
                if norm not in tag_seen:
                    tag_seen.add(norm)
                    aliases_by_tag.setdefault(canonical_tag, []).append(alias_str)

    return {tag: sorted(aliases_by_tag[tag]) for tag in sorted(aliases_by_tag.keys())}
