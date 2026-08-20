"""Aggregate metrics produced by TagGraph extraction passes."""

from dataclasses import dataclass, field
import math
from typing import Any, Iterable, Mapping, MutableMapping, Sequence

from src.evaluations.benchmarking.contracts import IngestionCaseResult
from src.evaluations.benchmarking.runtime_contracts import CaseRunSummary

TURN_TO_CASE_METRIC_KEYS: tuple[tuple[str, str, str], ...] = (
    ("mapping", "canonical_root_rewrites", "pass3_canonical_root_rewrites"),
    ("pruning", "proposed_tags", "pass4_proposed_tags"),
    ("pruning", "resolution_groups", "pass4_resolution_groups"),
    ("pruning", "deterministic_groups", "pass4_deterministic_groups"),
    ("pruning", "model_resolved_groups", "pass4_model_resolved_groups"),
    ("pruning", "final_tags", "pass4_final_tags"),
    ("pruning", "merged", "pass4_merged"),
    ("pruning", "reused_existing", "pass4_reused_existing"),
    ("pruning", "created_new", "pass4_created_new"),
)

INGESTION_METRIC_KEYS: tuple[str, ...] = (
    "pass3_proposed",
    "pass3_retained",
    "pass3_discarded",
    "pass3_expected",
    "pass3_lost",
    "pass4_proposed",
    "pass4_retained",
    "pass4_discarded",
    "turns_zero_surviving_tags",
    "pass3_canonical_root_rewrites",
    "pass4_proposed_tags",
    "pass4_resolution_groups",
    "pass4_deterministic_groups",
    "pass4_model_resolved_groups",
    "pass4_final_tags",
    "pass4_merged",
    "pass4_reused_existing",
    "pass4_created_new",
)


@dataclass
class IngestionMetricDetails:
    lost_candidate_ids: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def empty_ingestion_metrics() -> dict[str, int]:
    """Return a fresh dictionary initialized with 0 for all ingestion keys."""
    return {key: 0 for key in INGESTION_METRIC_KEYS}


def add_ingestion_metrics(
    destination: MutableMapping[str, int],
    source: Mapping[str, Any],
) -> None:
    """Add numeric ingestion metrics from source to destination in-place."""
    for key in INGESTION_METRIC_KEYS:
        val = source.get(key, 0)
        if isinstance(val, bool):
            int_val = 0
        else:
            try:
                int_val = int(val) if val is not None else 0
            except (ValueError, TypeError):
                int_val = 0
        destination[key] = destination.get(key, 0) + int_val


def extract_turn_ingestion_metrics(
    metrics: Mapping[str, Any],
) -> dict[str, int]:
    """Extract and strictly validate turn ingestion metrics into flat case keys."""
    if not isinstance(metrics, Mapping):
        raise ValueError("metrics must be a mapping")

    outer_keys = set(metrics.keys())
    allowed_outer = {"mapping", "pruning"}
    if not allowed_outer.issubset(outer_keys):
        missing = allowed_outer - outer_keys
        raise ValueError(f"Missing required metric stages: {missing}")
    if not outer_keys.issubset(allowed_outer):
        unexpected = outer_keys - allowed_outer
        raise ValueError(f"Unexpected outer metric keys: {unexpected}")

    mapping_stage = metrics["mapping"]
    pruning_stage = metrics["pruning"]

    if not isinstance(mapping_stage, Mapping):
        raise ValueError("mapping metrics stage must be a mapping")
    if not isinstance(pruning_stage, Mapping):
        raise ValueError("pruning metrics stage must be a mapping")

    # Validate mapping stage
    canonical_root_rewrites = 0
    if len(mapping_stage) > 0:
        req_mapping_keys = {
            "proposed",
            "retained",
            "discarded",
            "expected_candidates",
            "lost_candidates",
            "lost_candidate_ids",
        }
        opt_mapping_keys = {
            "canonical_root_rewrites",
            "recovered_reserved_preference_prefixes",
        }
        actual_mapping_keys = set(mapping_stage.keys())

        if not req_mapping_keys.issubset(actual_mapping_keys):
            missing = req_mapping_keys - actual_mapping_keys
            raise ValueError(f"mapping stage missing required keys: {missing}")
        if not actual_mapping_keys.issubset(req_mapping_keys | opt_mapping_keys):
            extra = actual_mapping_keys - (req_mapping_keys | opt_mapping_keys)
            raise ValueError(f"mapping stage has unexpected keys: {extra}")

        for k in req_mapping_keys - {"lost_candidate_ids"}:
            val = mapping_stage[k]
            if isinstance(val, bool) or not isinstance(val, int):
                raise ValueError(f"mapping {k} must be an integer, got {type(val)}")
            if val < 0:
                raise ValueError(f"mapping {k} must be non-negative, got {val}")

        for k in opt_mapping_keys & actual_mapping_keys:
            val = mapping_stage[k]
            if isinstance(val, bool) or not isinstance(val, int):
                raise ValueError(f"mapping {k} must be an integer, got {type(val)}")
            if val < 0:
                raise ValueError(f"mapping {k} must be non-negative, got {val}")

        lost_ids = mapping_stage["lost_candidate_ids"]
        if not isinstance(lost_ids, (list, tuple)):
            raise ValueError("mapping lost_candidate_ids must be a list or tuple")
        for elem in lost_ids:
            if not isinstance(elem, str):
                raise ValueError("lost_candidate_ids element must be a string")
            if len(elem) == 0:
                raise ValueError("lost_candidate_ids element must be non-empty")
        if len(set(lost_ids)) != len(lost_ids):
            raise ValueError("lost_candidate_ids elements must be unique")
        if len(lost_ids) != mapping_stage["lost_candidates"]:
            raise ValueError(
                f"lost_candidate_ids length ({len(lost_ids)}) must match lost_candidates ({mapping_stage['lost_candidates']})"
            )

        m_proposed = mapping_stage["proposed"]
        m_retained = mapping_stage["retained"]
        m_discarded = mapping_stage["discarded"]
        m_expected = mapping_stage["expected_candidates"]
        m_lost = mapping_stage["lost_candidates"]

        if m_proposed != m_retained + m_discarded:
            raise ValueError(
                f"mapping proposed ({m_proposed}) must equal retained ({m_retained}) + discarded ({m_discarded})"
            )
        if m_expected != m_proposed + m_lost:
            raise ValueError(
                f"mapping expected_candidates ({m_expected}) must equal proposed ({m_proposed}) + lost_candidates ({m_lost})"
            )

        canonical_root_rewrites = mapping_stage.get("canonical_root_rewrites", 0)

    # Validate pruning stage
    p_proposed_tags = 0
    p_res_groups = 0
    p_det_groups = 0
    p_mod_groups = 0
    p_final_tags = 0
    p_merged = 0
    p_reused = 0
    p_created = 0

    if len(pruning_stage) > 0:
        req_pruning_keys = {
            "proposed",
            "retained",
            "discarded",
            "proposed_tags",
            "resolution_groups",
            "deterministic_groups",
            "model_resolved_groups",
            "final_tags",
            "merged",
            "reused_existing",
            "created_new",
            "resolution_decisions",
        }
        actual_pruning_keys = set(pruning_stage.keys())

        if not req_pruning_keys.issubset(actual_pruning_keys):
            missing = req_pruning_keys - actual_pruning_keys
            raise ValueError(f"pruning stage missing required keys: {missing}")
        if not actual_pruning_keys.issubset(req_pruning_keys):
            extra = actual_pruning_keys - req_pruning_keys
            raise ValueError(f"pruning stage has unexpected keys: {extra}")

        for k in req_pruning_keys - {"resolution_decisions"}:
            val = pruning_stage[k]
            if isinstance(val, bool) or not isinstance(val, int):
                raise ValueError(f"pruning {k} must be an integer, got {type(val)}")
            if val < 0:
                raise ValueError(f"pruning {k} must be non-negative, got {val}")

        decisions = pruning_stage["resolution_decisions"]
        if not isinstance(decisions, (list, tuple)):
            raise ValueError("pruning resolution_decisions must be a list or tuple")

        p_proposed = pruning_stage["proposed"]
        p_retained = pruning_stage["retained"]
        p_discarded = pruning_stage["discarded"]
        p_proposed_tags = pruning_stage["proposed_tags"]
        p_res_groups = pruning_stage["resolution_groups"]
        p_det_groups = pruning_stage["deterministic_groups"]
        p_mod_groups = pruning_stage["model_resolved_groups"]
        p_final_tags = pruning_stage["final_tags"]
        p_merged = pruning_stage["merged"]
        p_reused = pruning_stage["reused_existing"]
        p_created = pruning_stage["created_new"]

        if p_discarded != 0:
            raise ValueError(f"pruning discarded must be 0, got {p_discarded}")
        if p_retained != p_proposed:
            raise ValueError(f"pruning retained ({p_retained}) must equal proposed ({p_proposed})")
        if p_res_groups != p_det_groups + p_mod_groups:
            raise ValueError(
                f"pruning resolution_groups ({p_res_groups}) must equal deterministic_groups ({p_det_groups}) + model_resolved_groups ({p_mod_groups})"
            )
        if p_final_tags != p_reused + p_created:
            raise ValueError(
                f"pruning final_tags ({p_final_tags}) must equal reused_existing ({p_reused}) + created_new ({p_created})"
            )
        if p_merged != p_retained - p_final_tags:
            raise ValueError(
                f"pruning merged ({p_merged}) must equal retained ({p_retained}) - final_tags ({p_final_tags})"
            )
        if p_final_tags > p_retained:
            raise ValueError(
                f"pruning final_tags ({p_final_tags}) cannot exceed retained ({p_retained})"
            )
        if p_det_groups > p_res_groups:
            raise ValueError(
                f"pruning deterministic_groups ({p_det_groups}) cannot exceed resolution_groups ({p_res_groups})"
            )
        if p_mod_groups > p_res_groups:
            raise ValueError(
                f"pruning model_resolved_groups ({p_mod_groups}) cannot exceed resolution_groups ({p_res_groups})"
            )
        if p_reused > p_final_tags:
            raise ValueError(
                f"pruning reused_existing ({p_reused}) cannot exceed final_tags ({p_final_tags})"
            )
        if p_created > p_final_tags:
            raise ValueError(
                f"pruning created_new ({p_created}) cannot exceed final_tags ({p_final_tags})"
            )

    return {
        "pass3_canonical_root_rewrites": canonical_root_rewrites,
        "pass4_proposed_tags": p_proposed_tags,
        "pass4_resolution_groups": p_res_groups,
        "pass4_deterministic_groups": p_det_groups,
        "pass4_model_resolved_groups": p_mod_groups,
        "pass4_final_tags": p_final_tags,
        "pass4_merged": p_merged,
        "pass4_reused_existing": p_reused,
        "pass4_created_new": p_created,
    }


def derive_ingestion_rates(
    metrics: Mapping[str, Any],
) -> dict[str, float | None]:
    """Derive non-additive rates from aggregate ingestion metrics."""
    final_tags = metrics.get("pass4_final_tags", 0)
    reused = metrics.get("pass4_reused_existing", 0)
    retained = metrics.get("pass4_retained", 0)
    created = metrics.get("pass4_created_new", 0)
    res_groups = metrics.get("pass4_resolution_groups", 0)
    mod_groups = metrics.get("pass4_model_resolved_groups", 0)

    reuse_rate = (float(reused) / float(final_tags)) if final_tags and final_tags > 0 else None
    new_paths_rate = (100.0 * float(created) / float(retained)) if retained and retained > 0 else None
    mod_res_rate = (float(mod_groups) / float(res_groups)) if res_groups and res_groups > 0 else None

    return {
        "existing_reuse_rate": reuse_rate,
        "new_paths_per_100_candidates": new_paths_rate,
        "model_resolution_rate": mod_res_rate,
    }


def format_ingestion_rate(value: float | None) -> str:
    """Format derived rate as fixed 4-decimal string or 'n/a'."""
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        raise ValueError("Rate value cannot be a boolean")
    if not isinstance(value, (int, float)):
        raise TypeError(f"Rate value must be float or None, got {type(value)}")
    if math.isnan(value) or math.isinf(value):
        raise ValueError(f"Rate value cannot be NaN or Inf, got {value}")
    return format(float(value), ".4f")


def aggregate_case_metrics(
    results: Iterable[IngestionCaseResult],
) -> dict[str, int]:
    """Aggregate metrics across multiple case results into a single dict."""
    dest = empty_ingestion_metrics()
    for res in results:
        if res.metrics:
            add_ingestion_metrics(dest, res.metrics)
    return dest


def extract_ingestion_metric_details(
    metrics: Mapping[str, Any],
) -> dict[str, Any]:
    """Extract non-numeric details like lost candidate IDs or warnings."""
    lost_ids = []
    if "mapping" in metrics and isinstance(metrics["mapping"], dict):
        lost_ids = metrics["mapping"].get("lost_candidate_ids", [])
    elif "lost_candidate_ids" in metrics:
        lost_ids = metrics["lost_candidate_ids"]

    return {
        "lost_candidate_ids": list(lost_ids),
        "warnings": list(metrics.get("warnings", [])),
    }


def summarize_case_results(
    results: Iterable[IngestionCaseResult],
) -> CaseRunSummary:
    """Construct a CaseRunSummary over multiple completed case results."""
    total_cases = 0
    succeeded_cases = 0
    failed_cases = 0
    skipped_interactions = 0
    processed_interactions = 0

    results_list = list(results)
    for res in results_list:
        total_cases += 1
        if res.failed_count == 0:
            succeeded_cases += 1
        else:
            failed_cases += 1

        for inter in res.interactions:
            processed_interactions += 1
            if inter.skipped_existing:
                skipped_interactions += 1

    agg_metrics = aggregate_case_metrics(results_list)

    return CaseRunSummary(
        total_cases=total_cases,
        succeeded_cases=succeeded_cases,
        failed_cases=failed_cases,
        skipped_interactions=skipped_interactions,
        processed_interactions=processed_interactions,
        metrics=agg_metrics,
    )
