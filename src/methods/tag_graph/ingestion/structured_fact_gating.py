"""Deterministic structured fact relevance gating against LLM-selected candidate evidence."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Tuple

from src.methods.tag_graph.ingestion.evidence import EvidenceStatus, match_evidence
from src.methods.tag_graph.ingestion.structured_facts import (
    StructuredFact,
    StructuredFactKind,
    StructuredFactSource,
)


@dataclass(frozen=True)
class StructuredFactGateDiagnostic:
    kind: StructuredFactKind
    source: StructuredFactSource
    evidence: str
    start: int
    end: int
    action: str
    matched_candidate_id: Optional[str]
    reason: str


@dataclass(frozen=True)
class StructuredFactGateResult:
    eligible_facts: Tuple[StructuredFact, ...]
    diagnostics: Tuple[StructuredFactGateDiagnostic, ...]


def gate_structured_facts(
    facts: Iterable[StructuredFact],
    selected_candidates: Iterable[dict],
    source_text: str,
    source: StructuredFactSource,
) -> StructuredFactGateResult:
    """Gate detected deterministic facts against Pass 1 / Pass 2 evidence spans."""

    evidence_spans: list[tuple[Optional[str], int, int]] = []
    if source_text:
        for candidate in selected_candidates:
            if not isinstance(candidate, dict):
                continue
            # A bounded ellipsis reconstruction expands an aggregate concept's
            # audit evidence to the complete exact source range.  That range
            # supports the aggregate only; it must not authorize promotion of
            # every number or date in the model-omitted interior as a separate
            # deterministic candidate.
            if candidate.get("_aggregate_range_reconstruction") is True:
                continue
            cand_id = candidate.get("id")
            cand_evidence = candidate.get("evidence")
            if not isinstance(cand_evidence, str) or not cand_evidence.strip():
                continue
            match = match_evidence(cand_evidence, current_source=source_text)
            if match.status == EvidenceStatus.CURRENT_SOURCE and match.spans:
                for span in match.spans:
                    evidence_spans.append((cand_id, span.start, span.end))

    eligible_facts: list[StructuredFact] = []
    diagnostics: list[StructuredFactGateDiagnostic] = []

    for fact in facts:
        if fact.source != source:
            raise ValueError(
                "StructuredFact source does not match relevance-gate source"
            )
        matched_candidate_id: Optional[str] = None

        is_eligible = False

        if not evidence_spans:
            action = "suppressed"
            reason = "no_selected_evidence"
        else:
            for cand_id, span_start, span_end in evidence_spans:
                if span_start <= fact.start and fact.end <= span_end:
                    is_eligible = True
                    matched_candidate_id = cand_id
                    break
            if is_eligible:
                action = "eligible"
                reason = "inside_selected_evidence"
            else:
                action = "suppressed"
                reason = "outside_selected_evidence"

        if is_eligible:
            eligible_facts.append(fact)

        diagnostics.append(
            StructuredFactGateDiagnostic(
                kind=fact.kind,
                source=source,
                evidence=fact.evidence,
                start=fact.start,
                end=fact.end,
                action=action,
                matched_candidate_id=matched_candidate_id,
                reason=reason,
            )
        )

    return StructuredFactGateResult(
        eligible_facts=tuple(eligible_facts),
        diagnostics=tuple(diagnostics),
    )


__all__ = [
    "StructuredFactGateDiagnostic",
    "StructuredFactGateResult",
    "gate_structured_facts",
]
