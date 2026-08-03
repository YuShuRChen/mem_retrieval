"""Deterministic preference-index tags derived from retained Pass 4 mappings."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from src.methods.tag_graph.preference import (
    PREFERENCE_CANDIDATE_TYPE,
    to_preference_tag,
)


def retained_preference_tags(
    retained_mappings: Iterable[Mapping],
    candidates: Iterable[Mapping],
) -> list[str]:
    candidate_types = {
        str(candidate.get("id", "")).strip(): str(
            candidate.get("type", "")
        ).strip().lower()
        for candidate in candidates
    }

    preference_tags = []
    seen = set()
    for mapping in retained_mappings:
        candidate_ids = mapping.get("candidate_ids", [])
        if not isinstance(candidate_ids, list):
            continue
        inferred_preference = mapping.get("is_preference") is True
        original_preference = any(
            candidate_types.get(str(candidate_id).strip())
            == PREFERENCE_CANDIDATE_TYPE
            for candidate_id in candidate_ids
        )
        if not inferred_preference and not original_preference:
            continue

        tag = mapping.get("tag")
        if not isinstance(tag, str) or not tag.strip():
            continue
        preference_tag = to_preference_tag(tag)
        if preference_tag not in seen:
            seen.add(preference_tag)
            preference_tags.append(preference_tag)

    return preference_tags
