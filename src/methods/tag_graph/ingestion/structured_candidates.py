"""Conversion of structured facts into ingestion candidates."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Dict, Mapping, Sequence, Tuple

from src.methods.tag_graph.ingestion.structured_facts import (
    StructuredFact,
    StructuredFactKind,
    StructuredFactSource,
)

KIND_TYPE_MAP: Mapping[StructuredFactKind, Tuple[str, str]] = {
    StructuredFactKind.MONEY: ("fact", "what"),
    StructuredFactKind.PERCENTAGE: ("fact", "what"),
    StructuredFactKind.COUNT: ("fact", "what"),
    StructuredFactKind.DATE: ("temporal", "when"),
    StructuredFactKind.TIME: ("temporal", "when"),
    StructuredFactKind.TIME_RANGE: ("temporal", "when"),
    StructuredFactKind.DURATION: ("temporal", "when"),
    StructuredFactKind.FREQUENCY: ("temporal", "when"),
    StructuredFactKind.MEASUREMENT: ("fact", "what"),
    StructuredFactKind.DIMENSIONS: ("fact", "what"),
}


@dataclass(frozen=True)
class StructuredCandidateResult:
    candidates: Tuple[Dict[str, Any], ...]
    fact_by_candidate_id: Mapping[str, StructuredFact]


def structured_facts_to_candidates(
    facts: Sequence[StructuredFact],
) -> StructuredCandidateResult:
    """Converts structured facts into Pass 3 candidate dictionaries and provenance mapping."""
    candidates = []
    provenance_map: Dict[str, StructuredFact] = {}

    user_counter = 1
    assistant_counter = 1

    for fact in facts:
        if fact.source == StructuredFactSource.USER:
            cid = f"du{user_counter}"
            user_counter += 1
        elif fact.source == StructuredFactSource.ASSISTANT:
            cid = f"da{assistant_counter}"
            assistant_counter += 1
        else:
            raise ValueError(
                f"Invalid StructuredFactSource: {fact.source!r}"
            )


        cand_type, category = KIND_TYPE_MAP[fact.kind]


        cand = {
            "id": cid,
            "type": cand_type,
            "category": category,
            "content": fact.content,
            "evidence": fact.evidence,
        }

        candidates.append(cand)
        provenance_map[cid] = fact

    return StructuredCandidateResult(
        candidates=tuple(candidates),
        fact_by_candidate_id=MappingProxyType(provenance_map),
    )
