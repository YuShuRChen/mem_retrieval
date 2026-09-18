"""Preservation checks and diagnostics for mapped structured facts."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, List, Mapping, Sequence, Tuple, Optional

from src.methods.tag_graph.ingestion.structured_facts import (
    StructuredFact,
    StructuredFactKind,
)


@dataclass(frozen=True)
class StructuredMappingDiagnostic:
    candidate_id: str
    structured_fact_id: str
    kind: StructuredFactKind
    mapped_tag: str
    final_tag: str
    mapped_preserved: bool
    final_preserved: bool
    preservation_status: str  # "preserved" | "possibly_generalized" | "uncheckable"


def is_fact_preserved_in_tag(fact: StructuredFact, tag: str) -> bool:
    """Evaluates whether key numeric and semantic elements of a StructuredFact survive in a tag string."""
    if not tag:
        return False

    tag_clean = tag.lower().replace("_", " ").replace("-", " ")
    tag_tokens = set(re.findall(r"\w+", tag_clean))

    norm = fact.normalized
    kind = fact.kind

    if kind == StructuredFactKind.MONEY:
        amount_str = str(norm["amount"]).split(".")[0]
        period = norm.get("period")
        has_amount = amount_str in tag_clean or amount_str in tag_tokens
        has_period = (period is None) or (period in tag_clean)
        return has_amount and has_period

    elif kind == StructuredFactKind.PERCENTAGE:
        val_str = str(norm["value"]).split(".")[0]
        return val_str in tag_clean or val_str in tag_tokens

    elif kind == StructuredFactKind.COUNT:
        val_str = str(norm["value"])
        obj = norm["object"]
        has_val = val_str in tag_clean or val_str in tag_tokens
        has_obj = any(obj in t or t in obj for t in tag_tokens)
        return has_val and has_obj

    elif kind == StructuredFactKind.DATE:
        y = str(norm.get("year")) if norm.get("year") else ""
        m = str(norm.get("month")) if norm.get("month") else ""
        has_y = not y or (y in tag_clean)
        has_m = not m or (m in tag_clean)
        return has_y and has_m

    elif kind == StructuredFactKind.TIME:
        h_str = f"{norm['hour']:02d}"
        h_short = str(norm["hour"])
        return h_str in tag_clean or h_short in tag_clean

    elif kind == StructuredFactKind.TIME_RANGE:
        sh_str = str(norm["start_hour"])
        eh_str = str(norm["end_hour"])
        return (sh_str in tag_clean or f"{norm['start_hour']:02d}" in tag_clean) and (
            eh_str in tag_clean or f"{norm['end_hour']:02d}" in tag_clean
        )

    elif kind == StructuredFactKind.DURATION:
        val_str = str(norm["value"]).split(".")[0]
        unit = norm["unit"]
        has_val = val_str in tag_clean or val_str in tag_tokens
        has_unit = any(unit in t or t in unit for t in tag_tokens)
        return has_val and has_unit

    elif kind == StructuredFactKind.FREQUENCY:
        cnt_str = str(norm["count"]).split(".")[0]
        period = norm["period"]
        has_cnt = cnt_str in tag_clean or cnt_str in tag_tokens
        has_period = period in tag_clean
        return has_cnt and has_period

    elif kind == StructuredFactKind.MEASUREMENT:
        val_str = str(norm["value"]).split(".")[0]
        unit = norm["unit"]
        has_val = val_str in tag_clean or val_str in tag_tokens
        has_unit = any(unit in t or t in unit for t in tag_tokens)
        return has_val and has_unit

    elif kind == StructuredFactKind.DIMENSIONS:
        vals = [str(v).split(".")[0] for v in norm["values"]]
        unit = norm["unit"]
        has_vals = all(v in tag_clean for v in vals)
        has_unit = any(unit in t or t in unit for t in tag_tokens)
        return has_vals and has_unit

    return False


def check_structured_mapping_preservation(
    candidate_id: str,
    fact: StructuredFact,
    mapped_tag: str,
    final_tag: str,
    structured_fact_id: str = "",
) -> StructuredMappingDiagnostic:
    """Checks whether key elements of a StructuredFact survive in Pass 3 (mapped_tag) and Pass 4 (final_tag)."""
    fact_id = structured_fact_id or candidate_id

    if not mapped_tag and not final_tag:
        return StructuredMappingDiagnostic(
            candidate_id=candidate_id,
            structured_fact_id=fact_id,
            kind=fact.kind,
            mapped_tag=mapped_tag,
            final_tag=final_tag,
            mapped_preserved=False,
            final_preserved=False,
            preservation_status="uncheckable",
        )

    mapped_preserved = is_fact_preserved_in_tag(fact, mapped_tag)
    final_preserved = is_fact_preserved_in_tag(fact, final_tag)

    if final_tag:
        status = "preserved" if final_preserved else "possibly_generalized"
    else:
        status = "preserved" if mapped_preserved else "possibly_generalized"

    return StructuredMappingDiagnostic(
        candidate_id=candidate_id,
        structured_fact_id=fact_id,
        kind=fact.kind,
        mapped_tag=mapped_tag,
        final_tag=final_tag,
        mapped_preserved=mapped_preserved,
        final_preserved=final_preserved,
        preservation_status=status,
    )


def audit_turn_preservation(
    proposed_mappings: Sequence[Mapping[str, Any]] = (),
    deterministic_fact_map: Mapping[str, StructuredFact] = None,
    retained_mappings: Sequence[Mapping[str, Any]] = (),
    candidate_provenance: Mapping[str, Any] = None,
    *args,
    **kwargs,
) -> Tuple[StructuredMappingDiagnostic, ...]:
    """Audits structured facts through Pass 3 (proposed_mappings) and Pass 4 (retained_mappings).

    Supports positional legacy callers:
        audit_turn_preservation(mappings, deterministic_fact_map)
    as well as keyword multi-stage callers:
        audit_turn_preservation(
            proposed_mappings=...,
            retained_mappings=...,
            deterministic_fact_map=...,
            candidate_provenance=...
        )
    """
    # Parse positional legacy call if passed
    if args:
        if len(args) >= 1 and deterministic_fact_map is None:
            deterministic_fact_map = args[0]

    # Handle single mapping sequence passed positionally as proposed_mappings
    if deterministic_fact_map is None:
        deterministic_fact_map = {}

    if not deterministic_fact_map:
        return ()

    # 1. Build Pass 3 tag index (pass3_tag_by_candidate)
    pass3_tag_by_candidate: dict[str, str] = {}
    for m in proposed_mappings:
        cid = str(m.get("candidate_id", ""))
        tag = str(m.get("tag", m.get("mapped_tag", m.get("proposed_tag", ""))))
        if cid:
            pass3_tag_by_candidate[cid] = tag

    # 2. Build Pass 4 final tag index (final_tag_by_candidate)
    final_tag_by_candidate: dict[str, str] = {}
    for rm in retained_mappings:
        tag = str(rm.get("tag", rm.get("final_tag", rm.get("mapped_tag", ""))))
        cids = rm.get("candidate_ids", [])
        if isinstance(cids, (list, tuple)):
            for cid in cids:
                final_tag_by_candidate[str(cid)] = tag
        elif rm.get("candidate_id"):
            final_tag_by_candidate[str(rm["candidate_id"])] = tag

    diagnostics: list[StructuredMappingDiagnostic] = []
    audited_fact_ids: set[str] = set()

    # 3. Trace structured facts through candidate_provenance
    if candidate_provenance:
        for cid, prov in candidate_provenance.items():
            sf_ids = getattr(prov, "structured_fact_ids", ())
            if isinstance(prov, dict):
                sf_ids = prov.get("structured_fact_ids", ())

            for fact_id in sf_ids:
                if fact_id in deterministic_fact_map:
                    audited_fact_ids.add(fact_id)
                    fact = deterministic_fact_map[fact_id]
                    mapped_tag = pass3_tag_by_candidate.get(cid, pass3_tag_by_candidate.get(fact_id, ""))
                    final_tag = final_tag_by_candidate.get(cid, final_tag_by_candidate.get(fact_id, ""))

                    diag = check_structured_mapping_preservation(
                        candidate_id=cid,
                        fact=fact,
                        mapped_tag=mapped_tag,
                        final_tag=final_tag,
                        structured_fact_id=fact_id,
                    )
                    diagnostics.append(diag)

    # 4. Fallback for any deterministic fact not covered via candidate_provenance
    for fact_id, fact in deterministic_fact_map.items():
        if fact_id not in audited_fact_ids:
            mapped_tag = pass3_tag_by_candidate.get(fact_id, "")
            final_tag = final_tag_by_candidate.get(fact_id, "")
            if mapped_tag or final_tag:
                diag = check_structured_mapping_preservation(
                    candidate_id=fact_id,
                    fact=fact,
                    mapped_tag=mapped_tag,
                    final_tag=final_tag,
                    structured_fact_id=fact_id,
                )
                diagnostics.append(diag)

    return tuple(diagnostics)
