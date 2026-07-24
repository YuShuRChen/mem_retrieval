"""Aggregate metrics produced by TagGraph extraction passes."""

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, MutableMapping

from src.evaluations.benchmarking.contracts import IngestionCaseResult
from src.evaluations.benchmarking.runtime_contracts import CaseRunSummary

INGESTION_METRIC_KEYS = (
    "pass3_proposed",
    "pass3_retained",
    "pass3_discarded",
    "pass3_expected",
    "pass3_lost",
    "pass4_proposed",
    "pass4_retained",
    "pass4_discarded",
    "turns_zero_surviving_tags",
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
        # Integer coercion policy (handle possible strings/coercions if present)
        try:
            int_val = int(val) if val is not None else 0
        except (ValueError, TypeError):
            int_val = 0
        destination[key] = destination.get(key, 0) + int_val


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
    # Check if there are lists under mapping/pruning stages
    lost_ids = []
    # If the metrics input has nested stages (like from TurnIngestionResult)
    if "mapping" in metrics and isinstance(metrics["mapping"], dict):
        lost_ids = metrics["mapping"].get("lost_candidate_ids", [])
    elif "lost_candidate_ids" in metrics:
        lost_ids = metrics["lost_candidate_ids"]
        
    return {
        "lost_candidate_ids": list(lost_ids),
        "warnings": list(metrics.get("warnings", []))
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
        metrics=agg_metrics
    )
