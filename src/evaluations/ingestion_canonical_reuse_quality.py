"""Canonical tag reuse and group resolution ingestion quality evaluation.

Evaluates whether source-derived tags are well formed, how recorded resolution
decisions structurally partition them, and whether paths are canonically
reused, independently of retrieval weighting and ranking.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import copy
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.benchmarks.note_identity import format_note_prefix
from src.methods.tag_graph.ingestion.contracts import FOUR_PASS_PIPELINE_VERSION
from src.methods.tag_graph.ingestion.decision_audit import (
    AUDIT_SCHEMA_VERSION,
    DecisionAuditError,
    _validate_audit_dict,
    decision_audit_path,
    load_decision_audit,
)
from src.ingestion.manifest import (
    IngestionManifest,
    upgrade_legacy_manifest,
)
from src.methods.tag_graph.canonical import NA
from src.methods.tag_graph.ingestion.canonical_reuse import (
    CANONICAL_ROOT_ALIASES,
    compare_canonical_tag_pair,
    comparison_tokens,
    tag_comparison_tokens,
)
from src.methods.tag_graph.notes import parse_note

QUALITY_SCHEMA_VERSION = "canonical_reuse_quality_v1"

EXCLUDED_CATEGORIES: frozenset[str] = frozenset({"extra"})
NEGATION_TOKENS: frozenset[str] = frozenset({"no", "not", "never", "without", "none"})

EXPECTED_TOP_KEYS = ("schema_version", "models", "overall", "integrity", "samples")
EXPECTED_MEASURE_KEYS = (
    "semantic_assignments",
    "unique_final_tags",
    "singleton_tags",
    "singleton_rate",
    "assignments_per_unique_tag",
    "reused_existing",
    "created_new",
    "reuse_rate",
    "new_paths_per_100_candidates",
    "resolution_groups",
    "deterministic_groups",
    "model_resolved_groups",
    "model_resolution_rate",
    "merge_factor",
    "outcomes",
    "canonical_root_violations",
    "likely_near_duplicate_pairs",
    "v2_decision_metrics_available",
)
EXPECTED_OUTCOME_KEYS = (
    "reuse_existing",
    "retain_proposed",
    "capacity_retained_proposed",
    "exact_existing",
    "exact_proposed",
    "isolated_new",
)
EXPECTED_SAMPLE_KEYS = (
    "benchmark",
    "model",
    "case_id",
    "interaction_id",
    "group_number",
    "candidate_ids",
    "proposed_tags",
    "outcome",
    "final_tag",
    "reason",
)
EXPECTED_ISSUE_KEYS = (
    "severity",
    "benchmark",
    "model",
    "case_id",
    "interaction_id",
    "code",
)


class CanonicalReuseQualityError(ValueError):
    """Raised when canonical reuse quality evaluation encounters strict-mode or integrity errors."""


def _is_exact_int(value: Any) -> bool:
    """Check if value is an exact int and not a bool."""
    return type(value) is int


def _is_semantic_assignment(category: str, tag: str) -> bool:
    """Determine if a tag assignment is a valid semantic assignment."""
    if not tag or tag == NA or tag.casefold() in ("n/a", "none", "unknown"):
        return False
    if category in EXCLUDED_CATEGORIES:
        return False
    if tag.startswith("preference/") or tag.startswith("alias:"):
        return False
    return True


def _has_canonical_root_violation(tag: str) -> bool:
    """Check if a semantic tag path violates canonical root aliases."""
    if not tag or "/" not in tag:
        return False
    root = tag.split("/", 1)[0]
    return root in CANONICAL_ROOT_ALIASES


def _validate_record_schema(record: Mapping[str, object]) -> tuple[bool, str]:
    """Validate top-level record keys and structure."""
    if not isinstance(record, Mapping):
        return False, "Case record must be a Mapping"
    expected_keys = {"benchmark", "model", "case_id", "assignments", "audits"}
    actual_keys = set(record.keys())
    if actual_keys != expected_keys:
        return False, f"Record keys {actual_keys} do not match expected {expected_keys}"
    for k in ("benchmark", "model", "case_id"):
        val = record[k]
        if not isinstance(val, str) or len(val) == 0 or val != val.strip():
            return False, f"Record field '{k}' must be a non-empty stripped string, got {val!r}"
    if not isinstance(record["assignments"], Sequence) or not isinstance(record["audits"], Sequence):
        return False, "Record assignments and audits must be sequences"
    return True, ""


def _validate_assignment_schema(assignment: Any) -> tuple[bool, str]:
    """Validate assignment dictionary structure with exact string types."""
    if not isinstance(assignment, Mapping):
        return False, "Assignment must be a Mapping"
    expected_keys = {"interaction_id", "note_prefix", "category", "tag"}
    if set(assignment.keys()) != expected_keys:
        return False, f"Assignment keys {set(assignment.keys())} do not match expected {expected_keys}"
    for k in expected_keys:
        val = assignment[k]
        if not isinstance(val, str) or len(val) == 0 or val != val.strip():
            return False, f"Assignment field '{k}' must be a non-empty stripped string, got {val!r}"
    return True, ""


def _tokenize_for_distinction(tag: str) -> frozenset[str]:
    """Tokenize a tag path for semantic distinction detection, cleaning prefix markers."""
    if not tag:
        return frozenset()
    clean_tag = tag
    if clean_tag.startswith("preference/"):
        clean_tag = clean_tag[len("preference/"):]
    if clean_tag.startswith("alias:"):
        clean_tag = clean_tag[len("alias:"):]
    return comparison_tokens(clean_tag)


def _is_negation_distinction_preserved(proposed_tags: Sequence[str]) -> bool:
    """Check if proposed tags in a split group contain distinct negation profiles."""
    if len(proposed_tags) < 2:
        return False
    profiles = []
    for tag in proposed_tags:
        toks = _tokenize_for_distinction(tag)
        profiles.append(set(toks) & NEGATION_TOKENS)
    for p in profiles[1:]:
        if p != profiles[0]:
            return True
    return False


def _is_numeric_distinction_preserved(proposed_tags: Sequence[str]) -> bool:
    """Check if proposed tags in a split group contain distinct numeric profiles."""
    if len(proposed_tags) < 2:
        return False
    profiles = []
    for tag in proposed_tags:
        toks = _tokenize_for_distinction(tag)
        profiles.append({t for t in toks if t.isdigit()})
    for p in profiles[1:]:
        if p != profiles[0]:
            return True
    return False


def analyze_canonical_reuse_quality(
    case_records: Sequence[Mapping[str, object]],
    *,
    sample_limit: int = 20,
    strict: bool = True,
) -> dict[str, object]:
    """Pure structural analyzer measuring canonical reuse and group resolution quality."""
    return _analyze_canonical_reuse_quality_impl(
        case_records,
        sample_limit=sample_limit,
        strict=strict,
        pipeline_version_by_case=None,
    )


def _analyze_canonical_reuse_quality_impl(
    case_records: Sequence[Mapping[str, object]],
    *,
    sample_limit: int = 20,
    strict: bool = True,
    pipeline_version_by_case: Mapping[tuple[str, str, str], str] | None = None,
) -> dict[str, object]:
    """Private core shared by the frozen public analyzer and historical evaluation.

    When pipeline_version_by_case is None (the public analyze_canonical_reuse_quality
    path), every audit is validated against the live production
    FOUR_PASS_PIPELINE_VERSION constant, unchanged from the frozen contract.

    When given, each audit's direct _validate_audit_dict re-check uses the
    MANIFEST-derived expected version for that audit's (benchmark, model, case_id)
    -- never the audit's own self-declared pipeline_version -- so an untrusted
    audit can never authorize its own version absent independent manifest
    evidence. Callers (the filesystem historical route) are responsible for
    building this map from each case's own manifest during the scan.
    """
    if type(sample_limit) is not int:
        raise TypeError(f"sample_limit must be an integer, got {type(sample_limit)}")
    if sample_limit < 0:
        raise CanonicalReuseQualityError(f"sample_limit must be non-negative, got {sample_limit}")
    if type(strict) is not bool:
        raise TypeError(f"strict must be an exact boolean, got {type(strict)}")
    if pipeline_version_by_case is not None and not isinstance(pipeline_version_by_case, Mapping):
        raise TypeError(f"pipeline_version_by_case must be a Mapping or None, got {type(pipeline_version_by_case)}")
    if not isinstance(case_records, Sequence):
        raise CanonicalReuseQualityError("case_records must be a sequence")

    # Integrity tracking
    integrity_issues: list[dict[str, object]] = []
    error_count = 0
    warning_count = 0

    # Group records by model
    records_by_model: dict[str, list[Mapping[str, object]]] = defaultdict(list)

    for rec_idx, rec in enumerate(case_records):
        valid, err_msg = _validate_record_schema(rec)
        if not valid:
            if strict:
                raise CanonicalReuseQualityError(f"Record #{rec_idx} invalid: {err_msg}")
            integrity_issues.append({
                "severity": "error",
                "benchmark": str(rec.get("benchmark", "unknown")),
                "model": str(rec.get("model", "unknown")),
                "case_id": str(rec.get("case_id", f"case_{rec_idx}")),
                "interaction_id": "record_schema",
                "code": "record_schema_invalid",
            })
            error_count += 1
            continue

        model = str(rec["model"])
        records_by_model[model].append(rec)

    # Candidate sample pools from models where v2_decision_metrics_available is True
    valid_model_merges: list[dict[str, object]] = []
    valid_model_splits: list[dict[str, object]] = []
    valid_retained_proposed: list[dict[str, object]] = []
    valid_protected_splits: list[dict[str, object]] = []

    models_output: dict[str, dict[str, object]] = {}

    # Code-point sorted models
    for model in sorted(records_by_model.keys()):
        model_records = records_by_model[model]

        model_v2_available = True
        total_semantic_assignments = 0
        total_root_violations = 0

        model_unique_final_tags = 0
        model_singleton_tags = 0

        model_retained_candidates = 0
        model_created_new = 0
        model_reused_existing = 0
        model_final_tags_sum = 0
        model_resolution_groups = 0
        model_deterministic_groups = 0
        model_resolved_groups = 0
        model_outcomes: Counter[str] = Counter({k: 0 for k in EXPECTED_OUTCOME_KEYS})

        model_near_duplicate_pairs: set[tuple[str, str, int, tuple[str, ...]]] = set()

        # Temporary sample lists for this model
        model_merges: list[dict[str, object]] = []
        model_splits: list[dict[str, object]] = []
        model_retained: list[dict[str, object]] = []
        model_protected: list[dict[str, object]] = []

        for rec in model_records:
            benchmark = str(rec["benchmark"])
            case_id = str(rec["case_id"])
            assignments = rec["assignments"]
            audits = rec["audits"]

            # Process audits first so memory_worthy:false interactions can be
            # excluded from assignment/near-duplicate analysis below.
            non_memory_worthy_interactions: set[str] = set()

            if not audits:
                model_v2_available = False
            else:
                for audit in audits:
                    try:
                        if pipeline_version_by_case is not None:
                            expected_version = pipeline_version_by_case[(benchmark, model, case_id)]
                            _validate_audit_dict(audit, expected_pipeline_version=expected_version)
                        else:
                            _validate_audit_dict(audit)
                    except DecisionAuditError as err:
                        model_v2_available = False
                        if strict:
                            raise CanonicalReuseQualityError(f"Audit invalid in {case_id}: {err}") from err
                        err_msg = str(err).lower()
                        err_code = "audit_count_mismatch" if any(w in err_msg for w in ("count", "coverage", "decision", "length")) else "audit_metric_mismatch"
                        integrity_issues.append({
                            "severity": "error",
                            "benchmark": benchmark,
                            "model": model,
                            "case_id": case_id,
                            "interaction_id": str(audit.get("interaction_id", "turn_1")),
                            "code": err_code,
                        })
                        error_count += 1
                        continue

                    # A valid V2 audit with memory_worthy=False records that
                    # nothing was worth remembering. It carries no pruning
                    # counters (metrics.pruning is intentionally empty), so it
                    # contributes no decision metrics, outcomes, or samples.
                    if not audit["memory_worthy"]:
                        non_memory_worthy_interactions.add(str(audit["interaction_id"]))
                        continue

                    pruning = audit["metrics"]["pruning"]
                    model_retained_candidates += pruning["retained"]
                    model_created_new += pruning["created_new"]
                    model_reused_existing += pruning["reused_existing"]
                    model_final_tags_sum += pruning["final_tags"]
                    model_resolution_groups += pruning["resolution_groups"]
                    model_deterministic_groups += pruning["deterministic_groups"]
                    model_resolved_groups += pruning["model_resolved_groups"]

                    decisions = pruning["resolution_decisions"]
                    interaction_id = str(audit["interaction_id"])

                    # Group decisions by group_key
                    decisions_by_group_key: dict[str, list[Mapping[str, object]]] = defaultdict(list)
                    for dec in decisions:
                        gk = str(dec["group_key"])
                        decisions_by_group_key[gk].append(dec)

                    group_number_by_key: dict[str, int] = {}
                    current_group_num = 1
                    for dec in decisions:
                        gk = str(dec["group_key"])
                        if gk not in group_number_by_key:
                            group_number_by_key[gk] = current_group_num
                            current_group_num += 1

                    for dec in decisions:
                        outcome = str(dec["outcome"])
                        model_outcomes[outcome] += 1

                        gk = str(dec["group_key"])
                        g_num = group_number_by_key[gk]
                        cand_ids = list(dec.get("candidate_ids", []))
                        prop_tags = list(dec.get("proposed_tags", []))
                        final_tag = str(dec.get("final_tag", ""))
                        reason = str(dec.get("reason", ""))

                        sample_item = {
                            "benchmark": benchmark,
                            "model": model,
                            "case_id": case_id,
                            "interaction_id": interaction_id,
                            "group_number": g_num,
                            "candidate_ids": cand_ids,
                            "proposed_tags": prop_tags,
                            "outcome": outcome,
                            "final_tag": final_tag,
                            "reason": reason,
                        }

                        if outcome in {
                            "retain_proposed",
                            "capacity_retained_proposed",
                        }:
                            model_retained.append(sample_item)

                        if outcome == "retain_proposed":
                            if len(cand_ids) > 1:
                                model_merges.append(sample_item)

                            group_decs = decisions_by_group_key[gk]
                            if len(group_decs) > 1 or len({d.get("final_tag") for d in group_decs}) > 1:
                                model_splits.append(sample_item)

                                if _is_negation_distinction_preserved(prop_tags) or _is_numeric_distinction_preserved(prop_tags):
                                    model_protected.append(sample_item)

            # Process assignments (skip interactions whose audit is memory_worthy=false)
            case_semantic_tags: list[str] = []
            for assn in assignments:
                assn_valid, assn_err = _validate_assignment_schema(assn)
                if not assn_valid:
                    if strict:
                        raise CanonicalReuseQualityError(f"Assignment invalid in {case_id}: {assn_err}")
                    integrity_issues.append({
                        "severity": "error",
                        "benchmark": benchmark,
                        "model": model,
                        "case_id": case_id,
                        "interaction_id": str(assn.get("interaction_id", "")),
                        "code": "assignment_schema_invalid",
                    })
                    error_count += 1
                    continue

                if str(assn["interaction_id"]) in non_memory_worthy_interactions:
                    continue

                category = str(assn["category"])
                tag = str(assn["tag"])
                if _is_semantic_assignment(category, tag):
                    total_semantic_assignments += 1
                    case_semantic_tags.append(tag)
                    if _has_canonical_root_violation(tag):
                        total_root_violations += 1

            # Case-first singletons & unique tags
            case_tag_counts = Counter(case_semantic_tags)
            model_unique_final_tags += len(case_tag_counts)
            model_singleton_tags += sum(1 for cnt in case_tag_counts.values() if cnt == 1)

            # Near-duplicate review candidates in this case
            unique_case_tags = sorted(case_tag_counts.keys())
            for i, t1 in enumerate(unique_case_tags):
                for t2 in unique_case_tags[i + 1 :]:
                    # Exclusions
                    # 1. Parent/child
                    if t1.startswith(t2 + "/") or t2.startswith(t1 + "/"):
                        continue
                    if t1 == t2.rsplit("/", 1)[0] or t2 == t1.rsplit("/", 1)[0]:
                        continue
                    # 2. Negation difference
                    toks1 = tag_comparison_tokens(t1)
                    toks2 = tag_comparison_tokens(t2)
                    neg1 = set(toks1) & NEGATION_TOKENS
                    neg2 = set(toks2) & NEGATION_TOKENS
                    if neg1 != neg2:
                        continue
                    # 3. Numeric difference
                    num1 = {tok for tok in toks1 if tok.isdigit()}
                    num2 = {tok for tok in toks2 if tok.isdigit()}
                    if num1 != num2:
                        continue

                    # Score pair
                    match = compare_canonical_tag_pair(t1, t2)
                    if match is not None and match.score >= 6000:
                        min_p, max_p = (t1, t2) if t1 < t2 else (t2, t1)
                        model_near_duplicate_pairs.add((min_p, max_p, match.score, tuple(match.reasons)))

        # Build model statistics dictionary
        singleton_rate = (model_singleton_tags / model_unique_final_tags) if model_unique_final_tags > 0 else None
        assignments_per_unique_tag = (total_semantic_assignments / model_unique_final_tags) if model_unique_final_tags > 0 else None

        if model_v2_available:
            reuse_rate = (model_reused_existing / model_final_tags_sum) if model_final_tags_sum > 0 else None
            new_paths_per_100 = ((100.0 * model_created_new) / model_retained_candidates) if model_retained_candidates > 0 else None
            model_res_rate = (model_resolved_groups / model_resolution_groups) if model_resolution_groups > 0 else None
            merge_factor = (model_retained_candidates / model_final_tags_sum) if model_final_tags_sum > 0 else None
            outcomes_dict = dict(model_outcomes)
            reused_existing_val = model_reused_existing
            created_new_val = model_created_new
            res_groups_val = model_resolution_groups
            det_groups_val = model_deterministic_groups
            mod_groups_val = model_resolved_groups

            valid_model_merges.extend(model_merges)
            valid_model_splits.extend(model_splits)
            valid_retained_proposed.extend(model_retained)
            valid_protected_splits.extend(model_protected)
        else:
            reuse_rate = None
            new_paths_per_100 = None
            model_res_rate = None
            merge_factor = None
            outcomes_dict = None
            reused_existing_val = None
            created_new_val = None
            res_groups_val = None
            det_groups_val = None
            mod_groups_val = None

        sorted_near_dups = [
            {"path_a": p[0], "path_b": p[1], "score": p[2], "reasons": list(p[3])}
            for p in sorted(model_near_duplicate_pairs, key=lambda x: (x[0], x[1]))
        ]

        models_output[model] = {
            "semantic_assignments": total_semantic_assignments,
            "unique_final_tags": model_unique_final_tags,
            "singleton_tags": model_singleton_tags,
            "singleton_rate": singleton_rate,
            "assignments_per_unique_tag": assignments_per_unique_tag,
            "reused_existing": reused_existing_val,
            "created_new": created_new_val,
            "reuse_rate": reuse_rate,
            "new_paths_per_100_candidates": new_paths_per_100,
            "resolution_groups": res_groups_val,
            "deterministic_groups": det_groups_val,
            "model_resolved_groups": mod_groups_val,
            "model_resolution_rate": model_res_rate,
            "merge_factor": merge_factor,
            "outcomes": outcomes_dict,
            "canonical_root_violations": total_root_violations,
            "likely_near_duplicate_pairs": sorted_near_dups,
            "v2_decision_metrics_available": model_v2_available,
        }

    # Compute overall measures
    overall_v2_available = bool(models_output) and all(m["v2_decision_metrics_available"] for m in models_output.values())

    overall_semantic_assignments = sum(m["semantic_assignments"] for m in models_output.values())
    overall_unique_final_tags = sum(m["unique_final_tags"] for m in models_output.values())
    overall_singleton_tags = sum(m["singleton_tags"] for m in models_output.values())
    overall_root_violations = sum(m["canonical_root_violations"] for m in models_output.values())

    overall_singleton_rate = (overall_singleton_tags / overall_unique_final_tags) if overall_unique_final_tags > 0 else None
    overall_assignments_per_unique_tag = (overall_semantic_assignments / overall_unique_final_tags) if overall_unique_final_tags > 0 else None

    if overall_v2_available:
        sum_reused = sum(m["reused_existing"] for m in models_output.values() if m["reused_existing"] is not None)
        sum_created = sum(m["created_new"] for m in models_output.values() if m["created_new"] is not None)
        sum_res_groups = sum(m["resolution_groups"] for m in models_output.values() if m["resolution_groups"] is not None)
        sum_det_groups = sum(m["deterministic_groups"] for m in models_output.values() if m["deterministic_groups"] is not None)
        sum_mod_groups = sum(m["model_resolved_groups"] for m in models_output.values() if m["model_resolved_groups"] is not None)
        sum_final_tags = sum_reused + sum_created

        sum_retained = 0
        for rec in case_records:
            for aud in rec.get("audits", []):
                sum_retained += aud.get("metrics", {}).get("pruning", {}).get("retained", 0)

        overall_reuse_rate = (sum_reused / sum_final_tags) if sum_final_tags > 0 else None
        overall_new_paths_per_100 = ((100.0 * sum_created) / sum_retained) if sum_retained > 0 else None
        overall_model_res_rate = (sum_mod_groups / sum_res_groups) if sum_res_groups > 0 else None
        overall_merge_factor = (sum_retained / sum_final_tags) if sum_final_tags > 0 else None

        overall_outcomes = {k: sum(m["outcomes"][k] for m in models_output.values() if m["outcomes"]) for k in EXPECTED_OUTCOME_KEYS}
        overall_reused_val = sum_reused
        overall_created_val = sum_created
        overall_res_groups_val = sum_res_groups
        overall_det_groups_val = sum_det_groups
        overall_mod_groups_val = sum_mod_groups
    else:
        overall_reuse_rate = None
        overall_new_paths_per_100 = None
        overall_model_res_rate = None
        overall_merge_factor = None
        overall_outcomes = None
        overall_reused_val = None
        overall_created_val = None
        overall_res_groups_val = None
        overall_det_groups_val = None
        overall_mod_groups_val = None

    # Deduplicated overall near-duplicate queue
    all_near_dups: dict[tuple[str, str], dict[str, object]] = {}
    for m in models_output.values():
        for pair in m["likely_near_duplicate_pairs"]:
            k = (str(pair["path_a"]), str(pair["path_b"]))
            if k not in all_near_dups:
                all_near_dups[k] = pair

    sorted_overall_near_dups = [
        all_near_dups[k] for k in sorted(all_near_dups.keys())
    ]

    overall_output = {
        "semantic_assignments": overall_semantic_assignments,
        "unique_final_tags": overall_unique_final_tags,
        "singleton_tags": overall_singleton_tags,
        "singleton_rate": overall_singleton_rate,
        "assignments_per_unique_tag": overall_assignments_per_unique_tag,
        "reused_existing": overall_reused_val,
        "created_new": overall_created_val,
        "reuse_rate": overall_reuse_rate,
        "new_paths_per_100_candidates": overall_new_paths_per_100,
        "resolution_groups": overall_res_groups_val,
        "deterministic_groups": overall_det_groups_val,
        "model_resolved_groups": overall_mod_groups_val,
        "model_resolution_rate": overall_model_res_rate,
        "merge_factor": overall_merge_factor,
        "outcomes": overall_outcomes,
        "canonical_root_violations": overall_root_violations,
        "likely_near_duplicate_pairs": sorted_overall_near_dups,
        "v2_decision_metrics_available": overall_v2_available,
    }

    def _finalize_samples(raw_list: list[dict[str, object]]) -> list[dict[str, object]]:
        sorted_list = sorted(
            raw_list,
            key=lambda x: (
                x["benchmark"],
                x["model"],
                x["case_id"],
                x["interaction_id"],
                x["group_number"],
                x["candidate_ids"][0] if x["candidate_ids"] else "",
            ),
        )
        sliced = sorted_list[:sample_limit]
        return [copy.deepcopy(item) for item in sliced]

    if overall_v2_available:
        samples_output = {
            "model_merges": _finalize_samples(valid_model_merges),
            "model_splits": _finalize_samples(valid_model_splits),
            "retained_proposed": _finalize_samples(valid_retained_proposed),
            "protected_distinction_splits": _finalize_samples(valid_protected_splits),
        }
    else:
        samples_output = None

    integrity_output = {
        "warnings": warning_count,
        "errors": error_count,
        "issues": [copy.deepcopy(issue) for issue in integrity_issues],
    }

    return {
        "schema_version": QUALITY_SCHEMA_VERSION,
        "models": models_output,
        "overall": overall_output,
        "integrity": integrity_output,
        "samples": samples_output,
    }


def _scan_filesystem_cases(
    data_root: Path,
    *,
    models: Sequence[str] | None = None,
    case_ids: Sequence[str] | None = None,
    strict: bool = True,
    supported_pipeline_versions: frozenset[str] | None = None,
) -> tuple[list[dict[str, object]], list[dict[str, object]], dict[tuple[str, str, str], str]]:
    """Shared single-pass filesystem scanner returning (case_records, integrity_issues,
    manifest_pipeline_versions).

    A case's own manifest pipeline_version is ALWAYS validated against an
    allowed set -- {FOUR_PASS_PIPELINE_VERSION} by default (current-only,
    unchanged from prior behavior), or supported_pipeline_versions when given
    -- and every sidecar in that case is then validated against THAT case's
    exact manifest pipeline_version, so a sidecar declaring a different
    (even independently supported) version is rejected. This closes the gap
    where only the sidecar, never the manifest itself, was checked.

    manifest_pipeline_versions maps (benchmark, model, case_id) -> the
    manifest-derived expected pipeline_version for every case included in
    case_records, for use by historical-mode re-validation that must never
    trust an audit's own self-declared version.
    """
    if not isinstance(data_root, Path):
        raise TypeError(f"data_root must be a Path, got {type(data_root)}")
    if type(strict) is not bool:
        raise TypeError(f"strict must be an exact bool, got {type(strict)}")
    if models is not None and not isinstance(models, Sequence):
        raise TypeError(f"models must be a Sequence, got {type(models)}")
    if case_ids is not None and not isinstance(case_ids, Sequence):
        raise TypeError(f"case_ids must be a Sequence, got {type(case_ids)}")
    if supported_pipeline_versions is not None and not isinstance(supported_pipeline_versions, frozenset):
        raise TypeError(f"supported_pipeline_versions must be a frozenset or None, got {type(supported_pipeline_versions)}")

    if not data_root.exists():
        raise FileNotFoundError(f"Data root not found: {data_root}")

    models_set = set(models) if models is not None else None
    case_ids_set = set(case_ids) if case_ids is not None else None

    manifest_paths = sorted(data_root.glob("**/ingestion_manifest.json"))
    case_records: list[dict[str, object]] = []
    fs_issues: list[dict[str, object]] = []
    manifest_pipeline_versions: dict[tuple[str, str, str], str] = {}

    for manifest_path in manifest_paths:
        if not manifest_path.is_file():
            continue

        rel_parts = manifest_path.relative_to(data_root).parts
        if models_set is not None and len(rel_parts) >= 2:
            if rel_parts[0] not in models_set and not any(p in models_set for p in rel_parts[:-1]):
                continue
        if case_ids_set is not None and len(rel_parts) >= 3:
            if rel_parts[1] not in case_ids_set and not any(p in case_ids_set for p in rel_parts[:-1]):
                continue

        case_dir = manifest_path.parent

        try:
            raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if not isinstance(raw_manifest, Mapping):
                raise ValueError("Manifest JSON is not an object")

            manifest_version = raw_manifest.get("manifest_version", 1)
            if not _is_exact_int(manifest_version):
                raise ValueError(f"manifest_version must be an integer, got {type(manifest_version)}")

            # Full strict validation of V2 manifests
            if manifest_version >= 2:
                req_v2_str_fields = [
                    "benchmark",
                    "case_id",
                    "ingestion_mode",
                    "rendering_mode",
                    "input_modality",
                    "pipeline_version",
                    "provider",
                    "model",
                    "config_fingerprint",
                    "note_identity_version",
                ]
                for f in req_v2_str_fields:
                    val = raw_manifest.get(f)
                    if not isinstance(val, str) or len(val) == 0 or val != val.strip():
                        raise ValueError(f"V2 manifest field '{f}' must be a non-empty stripped string, got {val!r}")

                prompt_hashes = raw_manifest.get("prompt_hashes")
                if not isinstance(prompt_hashes, Mapping):
                    raise ValueError("V2 manifest prompt_hashes must be a mapping")
                expected_prompt_keys = {"user", "assistant", "mapping", "pruning"}
                if set(prompt_hashes.keys()) != expected_prompt_keys:
                    raise ValueError(
                        f"V2 manifest prompt_hashes keys {set(prompt_hashes.keys())} must match expected {expected_prompt_keys}"
                    )
                for ph_k in expected_prompt_keys:
                    ph_v = prompt_hashes[ph_k]
                    if not isinstance(ph_v, str) or len(ph_v) == 0 or ph_v != ph_v.strip():
                        raise ValueError(f"V2 prompt_hashes value for '{ph_k}' must be a non-empty stripped string, got {ph_v!r}")

            manifest = upgrade_legacy_manifest(raw_manifest)
        except Exception as err:
            if strict:
                raise CanonicalReuseQualityError(f"Malformed manifest in {case_dir}: {err}") from err
            fs_issues.append({
                "severity": "error",
                "benchmark": "locomo",
                "model": "unknown",
                "case_id": case_dir.name,
                "interaction_id": "manifest",
                "code": "manifest_invalid",
            })
            continue

        benchmark = manifest.source
        case_id = manifest.case_id
        model = manifest.model or "default"
        manifest_version = manifest.manifest_version

        # Scope filtering by selected models and case IDs
        if models_set is not None and model not in models_set:
            continue
        if case_ids_set is not None and case_id not in case_ids_set and case_dir.name not in case_ids_set:
            continue

        # Section 39/40: a case's own manifest pipeline_version must always be
        # a member of the allowed set -- {FOUR_PASS_PIPELINE_VERSION} in the
        # default current-only route, or the explicit supported set in the
        # historical route -- and every sidecar in this case is then checked
        # against THAT case's exact manifest version (below).
        allowed_pipeline_versions = (
            supported_pipeline_versions
            if supported_pipeline_versions is not None
            else frozenset({FOUR_PASS_PIPELINE_VERSION})
        )
        manifest_pipeline_version = manifest.method_identity.get("pipeline_version")
        if manifest_pipeline_version not in allowed_pipeline_versions:
            if strict:
                raise CanonicalReuseQualityError(
                    f"Manifest pipeline_version '{manifest_pipeline_version}' in {case_dir} "
                    f"is not in the supported set {sorted(allowed_pipeline_versions)}"
                )
            fs_issues.append({
                "severity": "error",
                "benchmark": benchmark,
                "model": model,
                "case_id": case_id,
                "interaction_id": "manifest",
                "code": "unsupported_pipeline_version",
            })
            continue
        expected_sidecar_pipeline_version: str = manifest_pipeline_version
        manifest_pipeline_versions[(benchmark, model, case_id)] = manifest_pipeline_version

        # 1. Collect and parse notes
        note_files = sorted(
            p for p in case_dir.glob("*.md")
            if p.is_file() and p.name != "ontology.md"
        )
        notes_by_prefix: dict[str, list[tuple[Path, Any]]] = defaultdict(list)
        for p in note_files:
            try:
                raw_note = p.read_text(encoding="utf-8")
                parsed_note = parse_note({"path": str(p), "content": raw_note})
                prefix = format_note_prefix(parsed_note.date, parsed_note.turn)
                notes_by_prefix[prefix].append((p, parsed_note))
            except Exception as err:
                if strict:
                    raise CanonicalReuseQualityError(f"Malformed note {p.name} in {case_dir}: {err}") from err
                fs_issues.append({
                    "severity": "error",
                    "benchmark": benchmark,
                    "model": model,
                    "case_id": case_id,
                    "interaction_id": p.stem,
                    "code": "note_invalid",
                })

        # 2. Collect and parse sidecars
        audit_dir = case_dir / ".ingestion_audit"
        sidecar_files = sorted(
            p for p in audit_dir.glob("*.json")
            if p.is_file()
        ) if audit_dir.is_dir() else []

        sidecars_by_prefix: dict[str, list[tuple[Path, dict[str, Any]]]] = defaultdict(list)
        for sidecar_p in sidecar_files:
            try:
                raw_sidecar = json.loads(sidecar_p.read_text(encoding="utf-8"))
                if not isinstance(raw_sidecar, Mapping):
                    raise DecisionAuditError(f"Malformed sidecar JSON at {sidecar_p}")
                sidecar_case_id = str(raw_sidecar.get("case_id", ""))
                if sidecar_case_id != case_id:
                    if strict:
                        raise CanonicalReuseQualityError(
                            f"Mismatched case_id in sidecar {sidecar_p.name}: expected {case_id}, got {sidecar_case_id}"
                        )
                    fs_issues.append({
                        "severity": "error",
                        "benchmark": benchmark,
                        "model": model,
                        "case_id": case_id,
                        "interaction_id": str(raw_sidecar.get("interaction_id", sidecar_p.stem)),
                        "code": "case_id_mismatch",
                    })
                    continue

                raw_prefix = raw_sidecar.get("note_prefix")
                if not isinstance(raw_prefix, str) or not raw_prefix.strip():
                    raise DecisionAuditError(f"Sidecar {sidecar_p.name} missing or invalid note_prefix")

                # Verify canonical decision_audit_path
                inter_id = str(raw_sidecar.get("interaction_id", ""))
                expected_sidecar_p = decision_audit_path(case_dir, inter_id)
                if sidecar_p.name != expected_sidecar_p.name:
                    if strict:
                        raise CanonicalReuseQualityError(
                            f"Sidecar {sidecar_p.name} in {case_dir} not at canonical decision_audit_path (expected {expected_sidecar_p.name})"
                        )
                    fs_issues.append({
                        "severity": "error",
                        "benchmark": benchmark,
                        "model": model,
                        "case_id": case_id,
                        "interaction_id": inter_id,
                        "code": "sidecar_invalid",
                    })
                    continue

                sidecars_by_prefix[raw_prefix].append((sidecar_p, raw_sidecar))
            except Exception as err:
                if strict and not isinstance(err, CanonicalReuseQualityError):
                    raise CanonicalReuseQualityError(f"Error reading sidecar {sidecar_p.name} in {case_dir}: {err}") from err
                elif strict:
                    raise
                fs_issues.append({
                    "severity": "error",
                    "benchmark": benchmark,
                    "model": model,
                    "case_id": case_id,
                    "interaction_id": sidecar_p.stem,
                    "code": "sidecar_invalid",
                })

        # 3. Check duplicate notes
        for prefix, n_list in notes_by_prefix.items():
            if len(n_list) > 1:
                if strict:
                    raise CanonicalReuseQualityError(
                        f"Duplicate notes for prefix '{prefix}' in {case_dir}: {[p.name for p, _ in n_list]}"
                    )
                fs_issues.append({
                    "severity": "error",
                    "benchmark": benchmark,
                    "model": model,
                    "case_id": case_id,
                    "interaction_id": f"turn_{n_list[0][1].turn}",
                    "code": "duplicate_note",
                })

        # 4. Check duplicate sidecars
        for prefix, s_list in sidecars_by_prefix.items():
            if len(s_list) > 1:
                if strict:
                    raise CanonicalReuseQualityError(
                        f"Duplicate sidecars for prefix '{prefix}' in {case_dir}: {[p.name for p, _ in s_list]}"
                    )
                fs_issues.append({
                    "severity": "error",
                    "benchmark": benchmark,
                    "model": model,
                    "case_id": case_id,
                    "interaction_id": str(s_list[0][1].get("interaction_id", "turn_1")),
                    "code": "duplicate_sidecar",
                })

        # 5. Check orphan sidecars (0 notes for sidecar prefix)
        for prefix, s_list in sidecars_by_prefix.items():
            if prefix not in notes_by_prefix or len(notes_by_prefix[prefix]) == 0:
                if strict:
                    raise CanonicalReuseQualityError(
                        f"Orphan sidecar '{s_list[0][0].name}' for prefix '{prefix}' in {case_dir}"
                    )
                fs_issues.append({
                    "severity": "warning",
                    "benchmark": benchmark,
                    "model": model,
                    "case_id": case_id,
                    "interaction_id": str(s_list[0][1].get("interaction_id", "turn_1")),
                    "code": "orphan_sidecar",
                })

        # 6. Check missing sidecars on V2 notes
        if manifest_version >= 2:
            for prefix, n_list in notes_by_prefix.items():
                if prefix not in sidecars_by_prefix or len(sidecars_by_prefix[prefix]) == 0:
                    if strict:
                        raise CanonicalReuseQualityError(
                            f"V2 note '{n_list[0][0].name}' missing sidecar for prefix '{prefix}' in {case_dir}"
                        )
                    fs_issues.append({
                        "severity": "error",
                        "benchmark": benchmark,
                        "model": model,
                        "case_id": case_id,
                        "interaction_id": f"turn_{n_list[0][1].turn}",
                        "code": "missing_sidecar",
                    })

        # 7. Build joined assignments and audits (only from valid joined pairs)
        assignments: list[dict[str, str]] = []
        audits: list[dict[str, object]] = []

        all_prefixes = sorted(set(notes_by_prefix.keys()) | set(sidecars_by_prefix.keys()))
        for prefix in all_prefixes:
            has_note = prefix in notes_by_prefix and len(notes_by_prefix[prefix]) == 1
            has_sidecar = prefix in sidecars_by_prefix and len(sidecars_by_prefix[prefix]) == 1

            # Only load sidecar into audits if there is a matching note (orphans do not contribute metrics)
            if has_sidecar and has_note:
                sidecar_p, raw_sidecar = sidecars_by_prefix[prefix][0]
                inter_id = str(raw_sidecar.get("interaction_id", ""))

                try:
                    loaded_audit = load_decision_audit(
                        sidecar_p,
                        expected_benchmark=benchmark,
                        expected_case_id=case_id,
                        expected_interaction_id=inter_id,
                        expected_note_prefix=prefix,
                        expected_pipeline_version=expected_sidecar_pipeline_version,
                    )
                    audits.append(loaded_audit)
                except DecisionAuditError as err:
                    if strict:
                        raise CanonicalReuseQualityError(f"Invalid sidecar {sidecar_p}: {err}") from err
                    fs_issues.append({
                        "severity": "error",
                        "benchmark": benchmark,
                        "model": model,
                        "case_id": case_id,
                        "interaction_id": inter_id,
                        "code": "sidecar_invalid",
                    })

            if has_note:
                note_p, parsed_note = notes_by_prefix[prefix][0]
                if has_sidecar:
                    interaction_id = str(sidecars_by_prefix[prefix][0][1].get("interaction_id", f"turn_{parsed_note.turn}"))
                else:
                    interaction_id = f"turn_{parsed_note.turn}"

                for cat, tag in parsed_note.tags:
                    if _is_semantic_assignment(cat, tag):
                        assignments.append({
                            "interaction_id": interaction_id,
                            "note_prefix": prefix,
                            "category": cat,
                            "tag": tag,
                        })

        case_records.append({
            "benchmark": benchmark,
            "model": model,
            "case_id": case_id,
            "assignments": assignments,
            "audits": audits,
        })

    return case_records, fs_issues, manifest_pipeline_versions


def _analyze_canonical_reuse_quality_from_filesystem_scoped(
    data_root: Path,
    *,
    models: Sequence[str] | None = None,
    case_ids: Sequence[str] | None = None,
    sample_limit: int = 20,
    strict: bool = True,
    supported_pipeline_versions: frozenset[str] | None = None,
) -> dict[str, object]:
    """Scoped internal filesystem analyzer supporting model and case filtering."""
    if not isinstance(data_root, Path):
        raise TypeError(f"data_root must be a Path, got {type(data_root)}")
    if type(strict) is not bool:
        raise TypeError(f"strict must be an exact bool, got {type(strict)}")
    if type(sample_limit) is not int:
        raise TypeError(f"sample_limit must be an integer, got {type(sample_limit)}")
    if sample_limit < 0:
        raise CanonicalReuseQualityError(f"sample_limit must be non-negative, got {sample_limit}")

    records, fs_issues, manifest_pipeline_versions = _scan_filesystem_cases(
        data_root=data_root,
        models=models,
        case_ids=case_ids,
        strict=strict,
        supported_pipeline_versions=supported_pipeline_versions,
    )
    if supported_pipeline_versions is not None:
        report = _analyze_canonical_reuse_quality_impl(
            records,
            sample_limit=sample_limit,
            strict=strict,
            pipeline_version_by_case=manifest_pipeline_versions,
        )
    else:
        report = analyze_canonical_reuse_quality(
            records,
            sample_limit=sample_limit,
            strict=strict,
        )

    if fs_issues:
        for issue in fs_issues:
            if issue["severity"] == "warning":
                report["integrity"]["warnings"] += 1
            else:
                report["integrity"]["errors"] += 1
        report["integrity"]["issues"].extend(fs_issues)

        affected_models = {issue["model"] for issue in fs_issues if issue["severity"] == "error" and issue["model"] != "unknown"}
        for m_name in affected_models:
            if m_name in report["models"]:
                report["models"][m_name]["v2_decision_metrics_available"] = False
                for field in (
                    "reused_existing",
                    "created_new",
                    "reuse_rate",
                    "new_paths_per_100_candidates",
                    "resolution_groups",
                    "deterministic_groups",
                    "model_resolved_groups",
                    "model_resolution_rate",
                    "merge_factor",
                    "outcomes",
                ):
                    report["models"][m_name][field] = None

        if any(issue["severity"] == "error" for issue in fs_issues):
            report["overall"]["v2_decision_metrics_available"] = False
            for field in (
                "reused_existing",
                "created_new",
                "reuse_rate",
                "new_paths_per_100_candidates",
                "resolution_groups",
                "deterministic_groups",
                "model_resolved_groups",
                "model_resolution_rate",
                "merge_factor",
                "outcomes",
            ):
                report["overall"][field] = None
            report["samples"] = None

    return report


def join_case_records_from_filesystem(
    data_root: Path,
    *,
    strict: bool = True,
) -> list[dict[str, object]]:
    """Join note files, manifests, and decision audits from the filesystem with exact prefix matching."""
    if not isinstance(data_root, Path):
        raise TypeError(f"data_root must be a Path, got {type(data_root)}")
    if type(strict) is not bool:
        raise TypeError(f"strict must be an exact bool, got {type(strict)}")
    records, _, _ = _scan_filesystem_cases(
        data_root=data_root,
        strict=strict,
    )
    return records


def analyze_canonical_reuse_quality_from_filesystem(
    data_root: Path,
    *,
    sample_limit: int = 20,
    strict: bool = True,
) -> dict[str, object]:
    """Join filesystem records and analyze canonical reuse quality with observable adapter warnings."""
    return _analyze_canonical_reuse_quality_from_filesystem_scoped(
        data_root=data_root,
        sample_limit=sample_limit,
        strict=strict,
    )


def analyze_historical_canonical_reuse_quality_from_filesystem(
    data_root: Path,
    *,
    supported_pipeline_versions: Sequence[str] | set[str] | frozenset[str],
    sample_limit: int = 20,
    strict: bool = True,
) -> dict[str, object]:
    """Historical-evaluation entry point (methodology Part VIII, Section 40).

    Unlike analyze_canonical_reuse_quality_from_filesystem (current-only,
    validates every sidecar against the live production
    FOUR_PASS_PIPELINE_VERSION), this entry point:

    1. Reads each case manifest's own pipeline_version.
    2. Rejects a case whose manifest pipeline_version is not a member of
       supported_pipeline_versions.
    3. Loads every sidecar in that case using THAT case's exact manifest
       pipeline_version as the expected value.
    4. Rejects a sidecar whose own declared pipeline_version differs from
       its case manifest's, even when both versions are independently
       members of supported_pipeline_versions.
    5. Re-validates each loaded audit using its own (already-confirmed)
       declared pipeline_version, never silently falling back to the live
       production constant.

    This is a separate, explicit route rather than a parameter on the
    frozen join_case_records_from_filesystem / analyze_canonical_reuse_
    quality_from_filesystem signatures, which remain current-only.
    """
    if not isinstance(data_root, Path):
        raise TypeError(f"data_root must be a Path, got {type(data_root)}")
    if type(strict) is not bool:
        raise TypeError(f"strict must be an exact bool, got {type(strict)}")
    if type(sample_limit) is not int:
        raise TypeError(f"sample_limit must be an integer, got {type(sample_limit)}")
    if sample_limit < 0:
        raise CanonicalReuseQualityError(f"sample_limit must be non-negative, got {sample_limit}")
    if not isinstance(supported_pipeline_versions, (set, frozenset, Sequence)) or isinstance(supported_pipeline_versions, str):
        raise TypeError(
            f"supported_pipeline_versions must be a set or sequence of strings, got {type(supported_pipeline_versions)}"
        )

    supported_set = frozenset(supported_pipeline_versions)
    if len(supported_set) == 0 or not all(isinstance(v, str) and len(v) > 0 for v in supported_set):
        raise CanonicalReuseQualityError(
            "supported_pipeline_versions must be a non-empty set of non-empty strings"
        )

    return _analyze_canonical_reuse_quality_from_filesystem_scoped(
        data_root=data_root,
        sample_limit=sample_limit,
        strict=strict,
        supported_pipeline_versions=supported_set,
    )


def render_canonical_reuse_quality_json(result: Mapping[str, object]) -> str:
    """Render canonical reuse quality analysis result as JSON string."""
    return json.dumps(result, indent=2)


def render_canonical_reuse_quality_summary(result: Mapping[str, object]) -> str:
    """Render canonical reuse quality analysis result as a human-readable Markdown summary."""
    lines: list[str] = [
        "# Canonical Tag Reuse & Group Resolution Quality",
        f"**Schema Version**: `{result.get('schema_version', QUALITY_SCHEMA_VERSION)}`",
        "",
    ]

    models = result.get("models", {})
    if isinstance(models, Mapping):
        for model_name, m_stats in models.items():
            lines.append(f"## Model: {model_name}")
            lines.append("| Metric | Value |")
            lines.append("| --- | --- |")
            for field in EXPECTED_MEASURE_KEYS:
                val = m_stats.get(field)
                label = field.replace("_", " ").title()
                if val is None:
                    display_val = "n/a"
                elif isinstance(val, float):
                    display_val = f"{val:.4f}"
                elif isinstance(val, (dict, list)):
                    display_val = json.dumps(val)
                else:
                    display_val = str(val)
                lines.append(f"| {label} | {display_val} |")
            lines.append("")

    overall = result.get("overall", {})
    if isinstance(overall, Mapping):
        lines.append("## Overall")
        lines.append("| Metric | Value |")
        lines.append("| --- | --- |")
        for field in EXPECTED_MEASURE_KEYS:
            val = overall.get(field)
            label = field.replace("_", " ").title()
            if val is None:
                display_val = "n/a"
            elif isinstance(val, float):
                display_val = f"{val:.4f}"
            elif isinstance(val, (dict, list)):
                display_val = json.dumps(val)
            else:
                display_val = str(val)
            lines.append(f"| {label} | {display_val} |")
        lines.append("")

    return "\n".join(lines)


def write_canonical_reuse_quality_report(
    result: Mapping[str, object],
    *,
    output_json: Path | None = None,
    output_summary: Path | None = None,
) -> None:
    """Explicit report writer that writes outputs only when destination paths are specified."""
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(render_canonical_reuse_quality_json(result), encoding="utf-8")

    if output_summary is not None:
        output_summary.parent.mkdir(parents=True, exist_ok=True)
        output_summary.write_text(render_canonical_reuse_quality_summary(result), encoding="utf-8")
