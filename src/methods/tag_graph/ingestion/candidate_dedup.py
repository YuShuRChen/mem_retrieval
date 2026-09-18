"""Deduplication of deterministic structured candidates against LLM extraction candidates."""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Dict, List, Mapping, Sequence, Set, Tuple

from src.methods.tag_graph.ingestion.structured_extraction import (
    extract_structured_facts,
)
from src.methods.tag_graph.ingestion.structured_facts import (
    StructuredFact,
    StructuredFactSource,
    structured_fact_identity,
)


@dataclass(frozen=True)
class CandidateProvenance:
    llm: bool
    deterministic: bool
    structured_fact_ids: Tuple[str, ...] = ()


@dataclass(frozen=True)
class CandidateMergeDiagnostic:
    deterministic_candidate_id: str
    action: str  # "covered_by_llm" | "added_deterministic"
    matched_candidate_id: str | None
    structured_identity: Tuple[Any, ...]
    reason: str = ""


@dataclass(frozen=True)
class CandidateMergeResult:
    candidates: Tuple[Dict[str, Any], ...]
    provenance: Mapping[str, CandidateProvenance]
    merge_diagnostics: Tuple[CandidateMergeDiagnostic, ...]


@dataclass(frozen=True)
class LLMStructuredCoverage:
    candidate_id: str
    content_identities: Set[Tuple[Any, ...]]
    evidence_identities: Set[Tuple[Any, ...]]


def merge_structured_candidates(
    llm_candidates: Sequence[Dict[str, Any]],
    deterministic_candidates: Sequence[Dict[str, Any]],
    deterministic_fact_map: Mapping[str, StructuredFact],
    source: StructuredFactSource = StructuredFactSource.USER,
) -> CandidateMergeResult:
    """Merges LLM and deterministic candidates using strict content-only single-fact deduplication."""
    final_candidates: List[Dict[str, Any]] = list(llm_candidates)
    provenance_map: Dict[str, Dict[str, Any]] = {}
    diagnostics: List[CandidateMergeDiagnostic] = []

    # Initialize provenance for LLM candidates
    for cand in llm_candidates:
        cid = str(cand["id"])
        provenance_map[cid] = {
            "llm": True,
            "deterministic": False,
            "structured_fact_ids": [],
        }

    # Extract structured content and evidence identities separately for LLM candidates
    llm_coverages: List[LLMStructuredCoverage] = []
    for cand in llm_candidates:
        cid = str(cand["id"])
        cnt_text = cand.get("content", "")
        ev_text = cand.get("evidence", "")

        cnt_facts = extract_structured_facts(cnt_text, source) if cnt_text else ()
        ev_facts = extract_structured_facts(ev_text, source) if ev_text else ()

        cnt_idents = {structured_fact_identity(f) for f in cnt_facts}
        ev_idents = {structured_fact_identity(f) for f in ev_facts}

        llm_coverages.append(
            LLMStructuredCoverage(
                candidate_id=cid,
                content_identities=cnt_idents,
                evidence_identities=ev_idents,
            )
        )

    # Process each deterministic candidate
    for det_cand in deterministic_candidates:
        dcid = str(det_cand["id"])
        det_fact = deterministic_fact_map.get(dcid)

        if not det_fact:
            # Fallback if fact metadata is missing
            final_candidates.append(det_cand)
            provenance_map[dcid] = {
                "llm": False,
                "deterministic": True,
                "structured_fact_ids": [dcid],
            }
            diagnostics.append(
                CandidateMergeDiagnostic(
                    deterministic_candidate_id=dcid,
                    action="added_deterministic",
                    matched_candidate_id=None,
                    structured_identity=(),
                    reason="missing_fact_metadata",
                )
            )
            continue

        det_ident = structured_fact_identity(det_fact)
        matching_llm_cid: str | None = None
        reason: str = "no_matching_content_identity"

        # Strict coverage check: LLM content must contain EXACTLY ONE unique structured fact identity matching det_ident
        for cov in llm_coverages:
            if len(cov.content_identities) == 1 and det_ident in cov.content_identities:
                matching_llm_cid = cov.candidate_id
                reason = "exact_single_content_identity"
                break

        if matching_llm_cid is None:
            # Determine diagnostic reason why candidate was retained
            for cov in llm_coverages:
                if det_ident in cov.content_identities and len(cov.content_identities) > 1:
                    reason = "ambiguous_multi_fact_content"
                    break
                elif det_ident in cov.evidence_identities:
                    reason = "evidence_only_match"
                    break

            # Uncovered / unsafe, add as deterministic candidate
            final_candidates.append(det_cand)
            provenance_map[dcid] = {
                "llm": False,
                "deterministic": True,
                "structured_fact_ids": [dcid],
            }
            diagnostics.append(
                CandidateMergeDiagnostic(
                    deterministic_candidate_id=dcid,
                    action="added_deterministic",
                    matched_candidate_id=None,
                    structured_identity=det_ident,
                    reason=reason,
                )
            )
        else:
            # Safely covered by existing LLM candidate
            prov = provenance_map[matching_llm_cid]
            prov["deterministic"] = True
            if dcid not in prov["structured_fact_ids"]:
                prov["structured_fact_ids"].append(dcid)

            diagnostics.append(
                CandidateMergeDiagnostic(
                    deterministic_candidate_id=dcid,
                    action="covered_by_llm",
                    matched_candidate_id=matching_llm_cid,
                    structured_identity=det_ident,
                    reason=reason,
                )
            )

    frozen_provenance = MappingProxyType(
        {
            cid: CandidateProvenance(
                llm=data["llm"],
                deterministic=data["deterministic"],
                structured_fact_ids=tuple(data["structured_fact_ids"]),
            )
            for cid, data in provenance_map.items()
        }
    )

    return CandidateMergeResult(
        candidates=tuple(final_candidates),
        provenance=frozen_provenance,
        merge_diagnostics=tuple(diagnostics),
    )
