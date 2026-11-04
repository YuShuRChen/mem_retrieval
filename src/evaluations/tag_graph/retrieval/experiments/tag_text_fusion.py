"""Run Experiment 3: fuse tag-derived and note-body candidate channels.

The experiment stops before final candidate ranking. It starts from either the
answerability-first or completeness-first tag filter selected by Experiment 2,
retains lexical-only, dense-only, and union tag ablations, then varies note-body
and 5W-facet recovery. Gold annotations are consulted only after candidate
generation.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Literal, Mapping, Sequence

from src.benchmarks.contracts import BenchmarkCase, BenchmarkQuery
from src.evaluations.tag_graph.retrieval.experiments.baselines import (
    ATANT_SPLITS,
    BENCHMARKS,
    DEFAULT_INGESTION_MODEL,
    INGESTION_MODELS,
    BenchmarkPaths,
    LoadedCondition,
    _catalog,
    _load_condition,
)
from src.evaluations.tag_graph.retrieval.experiments.embedding_tag_matching import (
    SELECTION_TOLERANCE,
    _evaluation_split,
)
from src.evaluations.tag_graph.retrieval.experiments.query_normalization import (
    LoadedCaseUnits,
    _git_head,
    _gold_units,
    _load_case_units,
    _manifest_identity,
    _sha256,
)
from src.methods.tag_graph.retrieval.features import build_session_features
from src.methods.tag_graph.retrieval.dense_tag_matching import (
    DEFAULT_DENSE_TAG_MODEL,
    DEFAULT_TAG_EMBEDDING_CACHE,
    DenseTagIndex,
    DenseTextEncoder,
    required_tag_texts,
)
from src.methods.tag_graph.retrieval.neural_ranking import DEFAULT_MODEL_CACHE
from src.methods.tag_graph.retrieval.filtering import (
    CandidateFusionResult,
    FusionStrategy,
    SessionFilter,
    expand_candidates_by_facet,
    facet_candidate_ids,
    fuse_candidate_channels,
    infer_query_facets,
)
from src.methods.tag_graph.retrieval.tag_candidates import (
    build_tag_nodes,
    candidate_sessions,
)
from src.methods.tag_graph.retrieval.tag_matching import (
    TAG_MATCHING_CONFIGS,
    rank_tag_matches,
)


ROOT = Path(__file__).resolve().parents[5]
DEFAULT_CORPUS_VERSION = "main"
DEFAULT_OUTPUT_DIR = (
    ROOT / "artifacts/evaluation_results/relation_hierarchy_v1/experiments/tag_text_fusion"
)
STRATEGIES: tuple[FusionStrategy, ...] = (
    "tags",
    "body",
    "union",
    "intersection",
    "two_tier",
    "adaptive_fallback",
)
DEFAULT_BODY_OVERLAPS = (1, 2, 3)
DEFAULT_FALLBACK_THRESHOLDS = (0, 1, 3)


@dataclass(frozen=True)
class FusionCondition:
    name: str
    strategy: FusionStrategy
    tag_source: Literal["lexical", "dense", "combined"] = "combined"
    body_min_overlap: int | None = None
    fallback_max_tag_candidates: int | None = None
    facet_expansion: Literal["none", "fallback", "always"] = "none"
    facet_max_base_candidates: int | None = None


def tag_baseline_conditions(
    selected_tag_source: Literal["dense", "combined"] = "combined",
) -> tuple[FusionCondition, ...]:
    """Return the three Experiment 2 tag channels used by Experiment 3."""
    return (
        FusionCondition("lexical_tags", "tags", tag_source="lexical"),
        FusionCondition("dense_tags", "tags", tag_source="dense"),
        FusionCondition("tags", "tags", tag_source=selected_tag_source),
    )


def build_conditions(
    *,
    strategies: Sequence[FusionStrategy],
    body_overlaps: Sequence[int],
    fallback_thresholds: Sequence[int],
    selected_tag_source: Literal["dense", "combined"] = "combined",
) -> tuple[FusionCondition, ...]:
    """Expand CLI choices into explicit, auditable fusion conditions."""
    conditions = []
    for strategy in strategies:
        if strategy == "tags":
            conditions.append(
                FusionCondition("tags", strategy, tag_source=selected_tag_source)
            )
            continue
        for overlap in body_overlaps:
            if strategy == "adaptive_fallback":
                for threshold in fallback_thresholds:
                    conditions.append(
                        FusionCondition(
                            f"adaptive_body_o{overlap}_tag_le_{threshold}",
                            strategy,
                            tag_source=selected_tag_source,
                            body_min_overlap=overlap,
                            fallback_max_tag_candidates=threshold,
                        )
                    )
            else:
                conditions.append(
                    FusionCondition(
                        f"{strategy}_body_o{overlap}",
                        strategy,
                        tag_source=selected_tag_source,
                        body_min_overlap=overlap,
                    )
                )
    return tuple(conditions)


def build_facet_conditions(
    body_overlaps: Sequence[int],
    selected_tag_source: Literal["dense", "combined"] = "combined",
) -> tuple[FusionCondition, ...]:
    """Add 5W-facet expansion conditions to the primary two-tier filter."""
    if 1 not in body_overlaps:
        return ()
    return (
        FusionCondition(
            "two_tier_body_o1_facet_if_empty",
            "two_tier",
            tag_source=selected_tag_source,
            body_min_overlap=1,
            facet_expansion="fallback",
            facet_max_base_candidates=0,
        ),
        FusionCondition(
            "two_tier_body_o1_facet_if_le_1",
            "two_tier",
            tag_source=selected_tag_source,
            body_min_overlap=1,
            facet_expansion="fallback",
            facet_max_base_candidates=1,
        ),
        FusionCondition(
            "two_tier_body_o1_facet_if_le_2",
            "two_tier",
            tag_source=selected_tag_source,
            body_min_overlap=1,
            facet_expansion="fallback",
            facet_max_base_candidates=2,
        ),
        FusionCondition(
            "two_tier_body_o1_facet_always",
            "two_tier",
            tag_source=selected_tag_source,
            body_min_overlap=1,
            facet_expansion="always",
        ),
    )


def _pipe(values: Iterable[str]) -> str:
    return "|".join(sorted(set(values)))


def _evaluate_result(
    *,
    benchmark: str,
    split: str,
    case: BenchmarkCase,
    query: BenchmarkQuery,
    condition: FusionCondition,
    result: CandidateFusionResult,
    gold: frozenset[str],
    annotation_status: str,
    annotation_details: Sequence[str],
    total_units: int,
    elapsed_seconds: float,
    query_facets: frozenset[str],
    primary_candidate_ids: frozenset[str],
    candidate_unit: str,
) -> dict[str, Any]:
    evaluable = annotation_status == "evaluable"
    selected = result.candidate_ids
    retained = selected & gold
    tag_retained = result.tag_candidates & gold
    tag_any = bool(tag_retained) if evaluable else None
    primary_any = bool(primary_candidate_ids & gold) if evaluable else None
    any_gold = bool(retained) if evaluable else None
    provenance = result.provenance
    tag_only = {
        unit_id
        for unit_id in selected
        if provenance[unit_id].matched_by_tags
        and not provenance[unit_id].matched_by_body
    }
    body_only = {
        unit_id
        for unit_id in selected
        if provenance[unit_id].matched_by_body
        and not provenance[unit_id].matched_by_tags
    }
    both = {
        unit_id
        for unit_id in selected
        if provenance[unit_id].matched_by_tags
        and provenance[unit_id].matched_by_body
    }
    tier_two = {
        unit_id for unit_id in selected if provenance[unit_id].tier == 2
    }
    facet_only = {
        unit_id
        for unit_id in selected
        if provenance[unit_id].matched_by_facet
        and not provenance[unit_id].matched_by_tags
        and not provenance[unit_id].matched_by_body
    }
    tier_three = {
        unit_id for unit_id in selected if provenance[unit_id].tier == 3
    }
    return {
        "benchmark": benchmark,
        "split": split,
        "evaluation_split": _evaluation_split(benchmark, split, case.case_id),
        "condition": condition.name,
        "strategy": condition.strategy,
        "tag_source": condition.tag_source,
        "body_min_overlap": condition.body_min_overlap,
        "fallback_max_tag_candidates": condition.fallback_max_tag_candidates,
        "facet_expansion": condition.facet_expansion,
        "facet_max_base_candidates": condition.facet_max_base_candidates,
        "query_facets": _pipe(query_facets),
        "candidate_unit": candidate_unit,
        "case_id": case.case_id,
        "query_id": query.query_id,
        "question_type": query.question_type,
        "question": query.question,
        "annotation_status": annotation_status,
        "annotation_details": _pipe(annotation_details),
        "evaluable": evaluable,
        "total_units": total_units,
        "gold_units": len(gold) if evaluable else None,
        "gold_unit_ids": _pipe(gold),
        "tag_candidates": len(result.tag_candidates),
        "body_candidates": len(result.body_candidates),
        "facet_candidates": len(result.facet_candidates),
        "candidate_units": len(selected),
        "candidate_fraction": len(selected) / total_units if total_units else None,
        "removed_fraction": 1 - len(selected) / total_units if total_units else None,
        "zero_candidates": not selected,
        "tag_only_candidates": len(tag_only),
        "body_only_candidates": len(body_only),
        "both_channel_candidates": len(both),
        "tier_two_candidates": len(tier_two),
        "facet_only_candidates": len(facet_only),
        "tier_three_candidates": len(tier_three),
        "body_fallback_used": result.body_fallback_used,
        "facet_expansion_used": result.facet_expansion_used,
        "any_gold_retained": any_gold,
        "all_gold_retained": gold <= selected if evaluable else None,
        "gold_recall": len(retained) / len(gold) if evaluable and gold else None,
        "any_gold_gain_vs_tags": (
            bool(any_gold and not tag_any) if evaluable else None
        ),
        "any_gold_loss_vs_tags": (
            bool(tag_any and not any_gold) if evaluable else None
        ),
        "any_gold_gain_vs_primary": (
            bool(any_gold and not primary_any) if evaluable else None
        ),
        "any_gold_loss_vs_primary": (
            bool(primary_any and not any_gold) if evaluable else None
        ),
        "new_gold_from_body_only": (
            len((retained - result.tag_candidates) & result.body_candidates)
            if evaluable
            else None
        ),
        "new_gold_from_facet_only": (
            len((retained - primary_candidate_ids) & result.facet_candidates)
            if evaluable
            else None
        ),
        "candidate_unit_ids": _pipe(selected),
        "retained_gold_unit_ids": _pipe(retained),
        "tag_candidate_unit_ids": _pipe(result.tag_candidates),
        "body_candidate_unit_ids": _pipe(result.body_candidates),
        "body_only_candidate_unit_ids": _pipe(body_only),
        "facet_candidate_unit_ids": _pipe(result.facet_candidates),
        "elapsed_seconds": elapsed_seconds,
    }


def run_condition(
    *,
    benchmark: str,
    split: str | None,
    paths: BenchmarkPaths,
    conditions: Sequence[FusionCondition],
    case_limit: int | None,
    query_limit: int | None,
    encoder: DenseTextEncoder,
    dense_threshold: float,
    dense_representation: Literal["full_path", "level_max"],
    selected_tag_source: Literal["dense", "combined"],
    corpus_version: str,
    ingestion_model: str,
    case_chunk_size: int,
    case_ids: frozenset[str] | None = None,
) -> tuple[list[dict[str, Any]], LoadedCondition, list[dict[str, Any]]]:
    loaded_condition = _load_condition(
        benchmark=benchmark,
        split=split,
        paths=paths,
        case_limit=case_limit,
        query_limit=query_limit,
    )
    body_overlaps = sorted(
        {
            condition.body_min_overlap
            for condition in conditions
            if condition.body_min_overlap is not None
        }
    )
    rows = []
    cache_records: list[dict[str, Any]] = []
    cases = tuple(
        case
        for case in loaded_condition.cases
        if case_ids is None or case.case_id in case_ids
    )
    if case_ids is not None and not cases:
        raise ValueError(
            f"none of the requested case IDs exist in {benchmark}:{split or 'all'}"
        )
    for chunk_start in range(0, len(cases), case_chunk_size):
        chunk = cases[chunk_start : chunk_start + case_chunk_size]
        prepared = []
        tag_texts: set[str] = set()
        query_texts: set[str] = set()
        for case in chunk:
            loaded = _load_case_units(
                condition=loaded_condition, case=case, candidate_unit="note"
            )
            features = build_session_features(loaded.units)
            nodes = build_tag_nodes(features)
            prepared.append((case, loaded, features, nodes))
            tag_texts.update(required_tag_texts(nodes))
            query_texts.update(
                query.question
                for query in loaded_condition.queries_by_case.get(case.case_id, ())
            )
        namespace = (
            f"{corpus_version}-{ingestion_model}-{benchmark}-"
            f"{split or 'all'}-cases-{chunk_start:05d}"
        )
        cached = encoder.encode_tag_texts(tag_texts, namespace=namespace)
        ordered_queries = tuple(sorted(query_texts))
        query_matrix, query_seconds = encoder.encode_queries(ordered_queries)
        query_embeddings = {
            text: query_matrix[index] for index, text in enumerate(ordered_queries)
        }
        cache_records.append(
            {
                "path": str(cached.cache_path),
                "hit": cached.cache_hit,
                "seconds": cached.elapsed_seconds,
                "bytes": cached.size_bytes,
                "tag_texts": len(tag_texts),
            }
        )
        amortized_query_seconds = (
            query_seconds / len(ordered_queries) if ordered_queries else 0.0
        )
        for case, loaded, features, nodes in prepared:
            body_filter = SessionFilter(features, normalization="morphological")
            dense_index = DenseTagIndex.build(nodes, cached.embeddings)
            for query in loaded_condition.queries_by_case.get(case.case_id, ()):
                gold, status, details = _gold_units(
                    benchmark=benchmark,
                    query=query,
                    loaded=loaded,
                    adapter=loaded_condition.adapter,
                )
                started = time.perf_counter()
                ranked_tags = rank_tag_matches(
                    query.question,
                    nodes,
                    config=TAG_MATCHING_CONFIGS["wordnet_specificity"],
                    limit=max(1, len(nodes)),
                )
                lexical_tag_ids = candidate_sessions(ranked_tags)
                dense_tag_ids = candidate_sessions(
                    dense_index.ranked(
                        query_embeddings[query.question],
                        representation=dense_representation,
                        threshold=dense_threshold,
                    )
                )
                combined_tag_ids = lexical_tag_ids | dense_tag_ids
                tag_ids_by_source = {
                    "lexical": lexical_tag_ids,
                    "dense": dense_tag_ids,
                    "combined": combined_tag_ids,
                }
                body_ids = {
                    overlap: body_filter.filter(
                        query.question,
                        mode="lexical",
                        min_overlap=overlap,
                    )
                    for overlap in body_overlaps
                }
                query_facets = infer_query_facets(query.question)
                facet_ids = facet_candidate_ids(features, query_facets)
                primary_ids = (
                    tag_ids_by_source[selected_tag_source]
                    | body_ids.get(1, frozenset())
                )
                matching_elapsed = (
                    time.perf_counter() - started + amortized_query_seconds
                )
                for condition in conditions:
                    started = time.perf_counter()
                    tag_ids = tag_ids_by_source[condition.tag_source]
                    body = (
                        body_ids[condition.body_min_overlap]
                        if condition.body_min_overlap is not None
                        else frozenset()
                    )
                    result = fuse_candidate_channels(
                        tag_ids,
                        body,
                        strategy=condition.strategy,
                        fallback_max_tag_candidates=(
                            condition.fallback_max_tag_candidates or 0
                        ),
                    )
                    if condition.facet_expansion != "none":
                        result = expand_candidates_by_facet(
                            result,
                            facet_ids,
                            max_base_candidates=(
                                None
                                if condition.facet_expansion == "always"
                                else condition.facet_max_base_candidates
                            ),
                        )
                    elapsed = matching_elapsed + time.perf_counter() - started
                    rows.append(
                        _evaluate_result(
                            benchmark=benchmark,
                            split=split or "all",
                            case=case,
                            query=query,
                            condition=condition,
                            result=result,
                            gold=gold,
                            annotation_status=status,
                            annotation_details=details,
                            total_units=len(loaded.units),
                            elapsed_seconds=elapsed,
                            query_facets=query_facets,
                            primary_candidate_ids=primary_ids,
                            candidate_unit=loaded.candidate_unit,
                        )
                    )
        del cached, query_matrix, query_embeddings, prepared
        gc.collect()
    return rows, loaded_condition, cache_records


def _mean(values: Iterable[Any]) -> float | None:
    present = [float(value) for value in values if value is not None and value != ""]
    return statistics.fmean(present) if present else None


def _percentile(values: Sequence[int], fraction: float) -> float | None:
    ordered = sorted(values)
    if not ordered:
        return None
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(ordered[lower])
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def summarize(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate all benchmark splits for each explicit fusion condition."""
    grouped: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["benchmark"], row["condition"])].append(row)
    output = []
    for (benchmark, condition), group in sorted(grouped.items()):
        evaluable = [row for row in group if row["evaluable"]]
        counts = [int(row["candidate_units"]) for row in evaluable]
        output.append(
            {
                "benchmark": benchmark,
                "condition": condition,
                "strategy": group[0]["strategy"],
                "tag_source": group[0]["tag_source"],
                "body_min_overlap": group[0]["body_min_overlap"],
                "fallback_max_tag_candidates": group[0][
                    "fallback_max_tag_candidates"
                ],
                "facet_expansion": group[0]["facet_expansion"],
                "facet_max_base_candidates": group[0][
                    "facet_max_base_candidates"
                ],
                "candidate_unit": group[0]["candidate_unit"],
                "queries": len(group),
                "evaluable_queries": len(evaluable),
                "non_evaluable_queries": len(group) - len(evaluable),
                "any_gold_retained": _mean(
                    row["any_gold_retained"] for row in evaluable
                ),
                "all_gold_retained": _mean(
                    row["all_gold_retained"] for row in evaluable
                ),
                "mean_gold_recall": _mean(row["gold_recall"] for row in evaluable),
                "mean_candidate_units": _mean(counts),
                "median_candidate_units": (
                    statistics.median(counts) if counts else None
                ),
                "p95_candidate_units": _percentile(counts, 0.95),
                "mean_candidate_fraction": _mean(
                    row["candidate_fraction"] for row in evaluable
                ),
                "mean_removed_fraction": _mean(
                    row["removed_fraction"] for row in evaluable
                ),
                "zero_candidate_rate": _mean(
                    row["zero_candidates"] for row in evaluable
                ),
                "mean_tag_candidates": _mean(
                    row["tag_candidates"] for row in evaluable
                ),
                "mean_body_candidates": _mean(
                    row["body_candidates"] for row in evaluable
                ),
                "mean_body_only_candidates": _mean(
                    row["body_only_candidates"] for row in evaluable
                ),
                "mean_facet_candidates": _mean(
                    row["facet_candidates"] for row in evaluable
                ),
                "mean_facet_only_candidates": _mean(
                    row["facet_only_candidates"] for row in evaluable
                ),
                "mean_tier_two_candidates": _mean(
                    row["tier_two_candidates"] for row in evaluable
                ),
                "fallback_rate": _mean(
                    row["body_fallback_used"] for row in evaluable
                ),
                "facet_expansion_rate": _mean(
                    row["facet_expansion_used"] for row in evaluable
                ),
                "any_gold_gained_vs_tags": sum(
                    bool(row["any_gold_gain_vs_tags"]) for row in evaluable
                ),
                "any_gold_lost_vs_tags": sum(
                    bool(row["any_gold_loss_vs_tags"]) for row in evaluable
                ),
                "any_gold_gained_vs_primary": sum(
                    bool(row["any_gold_gain_vs_primary"]) for row in evaluable
                ),
                "any_gold_lost_vs_primary": sum(
                    bool(row["any_gold_loss_vs_primary"]) for row in evaluable
                ),
                "mean_new_gold_from_body_only": _mean(
                    row["new_gold_from_body_only"] for row in evaluable
                ),
                "mean_new_gold_from_facet_only": _mean(
                    row["new_gold_from_facet_only"] for row in evaluable
                ),
                "mean_query_seconds": _mean(
                    row["elapsed_seconds"] for row in evaluable
                ),
            }
        )
    return output


PRIMARY_CONDITIONS = (
    "tags",
    "two_tier_body_o1",
    "two_tier_body_o1_facet_if_empty",
    "two_tier_body_o1_facet_if_le_1",
    "two_tier_body_o1_facet_if_le_2",
    "two_tier_body_o1_facet_always",
)


def select_primary_condition(
    rows: Sequence[Mapping[str, Any]],
    *,
    objective: Literal["any", "every"] = "any",
) -> dict[str, Any]:
    """Select a recovery policy under one predeclared coverage objective."""
    development = [
        row
        for row in rows
        if row["evaluation_split"] == "development" and row["evaluable"]
    ]
    summaries = summarize(development)
    by_condition: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in summaries:
        if row["condition"] in PRIMARY_CONDITIONS:
            by_condition[str(row["condition"])].append(row)
    candidates = []
    metric = "any_gold_retained" if objective == "any" else "all_gold_retained"
    for condition in PRIMARY_CONDITIONS:
        benchmark_rows = by_condition.get(condition, [])
        if not benchmark_rows:
            continue
        candidates.append(
            {
                "condition": condition,
                "benchmarks": len(benchmark_rows),
                "minimum_any_gold_retained": min(
                    float(row["any_gold_retained"]) for row in benchmark_rows
                ),
                "minimum_every_gold_retained": min(
                    float(row["all_gold_retained"]) for row in benchmark_rows
                ),
                "macro_any_gold_retained": statistics.fmean(
                    float(row["any_gold_retained"]) for row in benchmark_rows
                ),
                "macro_every_gold_retained": statistics.fmean(
                    float(row["all_gold_retained"]) for row in benchmark_rows
                ),
                "macro_gold_recall": statistics.fmean(
                    float(row["mean_gold_recall"]) for row in benchmark_rows
                ),
                "macro_candidate_fraction": statistics.fmean(
                    float(row["mean_candidate_fraction"])
                    for row in benchmark_rows
                ),
            }
        )
    if not candidates:
        raise ValueError("no primary Experiment 3 conditions were evaluated")
    benchmark_best = {
        benchmark: max(
            float(row[metric])
            for row in summaries
            if row["benchmark"] == benchmark
            and row["condition"] in PRIMARY_CONDITIONS
        )
        for benchmark in {str(row["benchmark"]) for row in summaries}
    }
    condition_by_benchmark = {
        str(condition): {
            str(row["benchmark"]): float(row[metric])
            for row in summaries
            if row["condition"] == condition
        }
        for condition in PRIMARY_CONDITIONS
    }
    eligible = [
        row
        for row in candidates
        if all(
            condition_by_benchmark[str(row["condition"])].get(benchmark, -1.0)
            >= best - SELECTION_TOLERANCE
            for benchmark, best in benchmark_best.items()
        )
    ]
    selected = min(
        eligible,
        key=lambda row: (
            row["macro_candidate_fraction"],
            -row["macro_any_gold_retained"],
            -row["macro_gold_recall"],
            -row["macro_every_gold_retained"],
            PRIMARY_CONDITIONS.index(row["condition"]),
        ),
    )
    return {
        **selected,
        "objective": objective,
        "selection_scope": "development",
        "selection_rule": (
            f"remain within 0.5 percentage points of each benchmark's best "
            f"development {objective}-evidence coverage, then minimize macro "
            "candidate fraction"
        ),
        "candidates": candidates,
    }


def paired_changes(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    baseline = {
        (row["benchmark"], row["split"], row["case_id"], row["query_id"]): row
        for row in rows
        if row["condition"] == "tags"
    }
    changes = []
    for row in rows:
        if row["condition"] == "tags" or not row["evaluable"]:
            continue
        key = (row["benchmark"], row["split"], row["case_id"], row["query_id"])
        reference = baseline[key]
        if (
            row["any_gold_retained"] == reference["any_gold_retained"]
            and row["all_gold_retained"] == reference["all_gold_retained"]
        ):
            continue
        changes.append(
            {
                "benchmark": row["benchmark"],
                "split": row["split"],
                "condition": row["condition"],
                "case_id": row["case_id"],
                "query_id": row["query_id"],
                "question_type": row["question_type"],
                "question": row["question"],
                "tag_any_gold": reference["any_gold_retained"],
                "condition_any_gold": row["any_gold_retained"],
                "tag_all_gold": reference["all_gold_retained"],
                "condition_all_gold": row["all_gold_retained"],
                "tag_candidates": reference["candidate_units"],
                "condition_candidates": row["candidate_units"],
                "gold_unit_ids": row["gold_unit_ids"],
                "retained_gold_unit_ids": row["retained_gold_unit_ids"],
                "body_only_candidate_unit_ids": row["body_only_candidate_unit_ids"],
            }
        )
    return changes


def remaining_any_gold_misses(
    rows: Sequence[Mapping[str, Any]],
    *,
    condition: str = "two_tier_body_o1",
) -> list[dict[str, Any]]:
    """Return evaluable queries for which the primary filter retains no gold."""
    return [
        {
            "benchmark": row["benchmark"],
            "split": row["split"],
            "case_id": row["case_id"],
            "query_id": row["query_id"],
            "question_type": row["question_type"],
            "question": row["question"],
            "classification": (
                "no_channel_candidates"
                if row["zero_candidates"]
                else "non_gold_candidates_only"
            ),
            "tag_candidates": row["tag_candidates"],
            "body_candidates": row["body_candidates"],
            "candidate_units": row["candidate_units"],
            "gold_units": row["gold_units"],
            "gold_unit_ids": row["gold_unit_ids"],
            "candidate_unit_ids": row["candidate_unit_ids"],
        }
        for row in rows
        if row["condition"] == condition
        and row["evaluable"]
        and not row["any_gold_retained"]
    ]


def normalized_candidate_rows(
    rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Store repeated tag/body sets once per query and channel setting."""
    output = []
    seen: set[tuple[str, str, str, str, str, int | None]] = set()
    for row in rows:
        common = (
            row["benchmark"],
            row["split"],
            row["case_id"],
            row["query_id"],
        )
        tag_source = str(row.get("tag_source", "combined"))
        tag_channel = "tags" if tag_source == "combined" else f"{tag_source}_tags"
        tag_key = (*common, tag_channel, None)
        if tag_key not in seen:
            seen.add(tag_key)
            output.append(
                {
                    "benchmark": row["benchmark"],
                    "split": row["split"],
                    "case_id": row["case_id"],
                    "query_id": row["query_id"],
                    "channel": tag_channel,
                    "min_overlap": None,
                    "candidate_units": row["tag_candidates"],
                    "candidate_unit_ids": row["tag_candidate_unit_ids"],
                }
            )
        overlap = row["body_min_overlap"]
        if overlap is None:
            continue
        body_key = (*common, "body", overlap)
        if body_key not in seen:
            seen.add(body_key)
            output.append(
                {
                    "benchmark": row["benchmark"],
                    "split": row["split"],
                    "case_id": row["case_id"],
                    "query_id": row["query_id"],
                    "channel": "body",
                    "min_overlap": overlap,
                    "candidate_units": row["body_candidates"],
                    "candidate_unit_ids": row["body_candidate_unit_ids"],
                }
            )
        facet_ids = row["facet_candidate_unit_ids"]
        facet_key = (*common, "facet", None)
        if facet_ids and facet_key not in seen:
            seen.add(facet_key)
            output.append(
                {
                    "benchmark": row["benchmark"],
                    "split": row["split"],
                    "case_id": row["case_id"],
                    "query_id": row["query_id"],
                    "channel": "facet",
                    "min_overlap": None,
                    "candidate_units": row["facet_candidates"],
                    "candidate_unit_ids": facet_ids,
                }
            )
    return output


def normalized_query_rows(
    rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Store query text once instead of repeating it for every condition."""
    output = []
    seen: set[tuple[str, str, str, str]] = set()
    for row in rows:
        key = (row["benchmark"], row["split"], row["case_id"], row["query_id"])
        if key in seen:
            continue
        seen.add(key)
        output.append(
            {
                "benchmark": row["benchmark"],
                "split": row["split"],
                "case_id": row["case_id"],
                "query_id": row["query_id"],
                "question_type": row["question_type"],
                "question": row["question"],
                "query_facets": row["query_facets"],
                "annotation_status": row["annotation_status"],
                "annotation_details": row["annotation_details"],
                "gold_unit_ids": row["gold_unit_ids"],
            }
        )
    return output


def compact_per_query_rows(
    rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Remove fields normalized into queries.csv and channel_candidates.csv."""
    normalized_fields = {
        "question",
        "annotation_details",
        "candidate_unit_ids",
        "tag_candidate_unit_ids",
        "body_candidate_unit_ids",
        "body_only_candidate_unit_ids",
        "facet_candidate_unit_ids",
    }
    return [
        {key: value for key, value in row.items() if key not in normalized_fields}
        for row in rows
    ]


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    columns: list[str] = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _display(value: Any) -> str:
    if value is None or value == "":
        return "—"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _write_summary(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    columns = (
        "benchmark",
        "condition",
        "evaluable_queries",
        "any_gold_retained",
        "all_gold_retained",
        "mean_gold_recall",
        "mean_candidate_units",
        "mean_candidate_fraction",
        "any_gold_gained_vs_tags",
        "any_gold_lost_vs_tags",
    )
    lines = [
        "# Tag and note-text candidate fusion",
        "",
        "The primary tag channel is the selected dense filter from Experiment 2. No final candidate ranking is used.",
        "",
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    lines.extend(
        "| " + " | ".join(_display(row[column]) for column in columns) + " |"
        for row in rows
    )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_figure(
    output_dir: Path,
    summaries: Sequence[Mapping[str, Any]],
) -> str:
    width, height = 930, 420
    left, top, plot_width, plot_height = 70, 45, 800, 315
    bottom = top + plot_height
    colors = {
        "atant": "#4C78A8",
        "locomo": "#F58518",
        "longmemeval": "#54A24B",
        "longmemeval_s_cleaned": "#E45756",
    }
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="20" y="24" font-family="sans-serif" font-size="16">Candidate fusion: gold survival versus retained fraction</text>',
        f'<line x1="{left}" y1="{bottom}" x2="{left + plot_width}" y2="{bottom}" stroke="#444"/>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" stroke="#444"/>',
        f'<text x="{left + plot_width / 2}" y="{height - 18}" text-anchor="middle" font-family="sans-serif" font-size="12">Mean candidate fraction</text>',
        f'<text x="18" y="{top + plot_height / 2}" transform="rotate(-90 18 {top + plot_height / 2})" text-anchor="middle" font-family="sans-serif" font-size="12">At least one gold retained</text>',
    ]
    for tick in range(6):
        value = tick / 5
        x = left + value * plot_width
        y = bottom - value * plot_height
        elements.extend(
            [
                f'<text x="{x:.1f}" y="{bottom + 16}" text-anchor="middle" font-family="sans-serif" font-size="9">{value:.1f}</text>',
                f'<text x="{left - 7}" y="{y + 3:.1f}" text-anchor="end" font-family="sans-serif" font-size="9">{value:.1f}</text>',
            ]
        )
    for row in summaries:
        x = left + min(1.0, float(row["mean_candidate_fraction"] or 0)) * plot_width
        y = bottom - min(1.0, float(row["any_gold_retained"] or 0)) * plot_height
        label = f'{row["benchmark"]}: {row["condition"]}'
        elements.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{colors[row["benchmark"]]}" opacity="0.72"><title>{label}</title></circle>'
        )
    for index, benchmark in enumerate(BENCHMARKS):
        x = left + index * 120
        elements.extend(
            [
                f'<circle cx="{x}" cy="{height - 42}" r="4" fill="{colors[benchmark]}"/>',
                f'<text x="{x + 9}" y="{height - 38}" font-family="sans-serif" font-size="10">{benchmark}</text>',
            ]
        )
    elements.append("</svg>")
    figures = output_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    path = figures / "coverage_vs_candidate_fraction.svg"
    path.write_text("\n".join(elements) + "\n", encoding="utf-8")
    return str(path)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark",
        action="append",
        choices=BENCHMARKS,
        help="Repeat to select benchmarks; defaults to all three.",
    )
    parser.add_argument(
        "--strategy",
        action="append",
        choices=STRATEGIES,
        help="Repeat to select fusion strategies; defaults to all.",
    )
    parser.add_argument("--body-overlap", type=int, action="append")
    parser.add_argument("--fallback-tag-threshold", type=int, action="append")
    parser.add_argument("--ingestion-model", choices=INGESTION_MODELS, default=DEFAULT_INGESTION_MODEL)
    parser.add_argument("--corpus-version", default=DEFAULT_CORPUS_VERSION)
    parser.add_argument("--corpus-root", type=Path)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--experiment2-selection",
        type=Path,
        help="Experiment 2 selected_any.json or selected_every.json.",
    )
    parser.add_argument(
        "--selection-objective",
        choices=("any", "every"),
        help="Coverage objective; defaults to the objective recorded in the Experiment 2 selection.",
    )
    parser.add_argument("--embedding-model", default=DEFAULT_DENSE_TAG_MODEL)
    parser.add_argument("--model-cache", type=Path, default=DEFAULT_MODEL_CACHE)
    parser.add_argument(
        "--tag-embedding-cache",
        type=Path,
        default=DEFAULT_TAG_EMBEDDING_CACHE,
    )
    parser.add_argument("--embedding-device", default="cpu")
    parser.add_argument("--case-chunk-size", type=int, default=25)
    parser.add_argument("--allow-model-download", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--query-limit", type=int)
    parser.add_argument(
        "--case-id",
        action="append",
        help=(
            "Repeat to evaluate explicit cases. This is intended for auditable "
            "supplements when previously incomplete corpus cases finish."
        ),
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run one case and at most five queries per benchmark condition.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    strategies = tuple(args.strategy or STRATEGIES)
    body_overlaps = tuple(sorted(set(args.body_overlap or DEFAULT_BODY_OVERLAPS)))
    fallback_thresholds = tuple(
        sorted(set(args.fallback_tag_threshold or DEFAULT_FALLBACK_THRESHOLDS))
    )
    if any(value < 1 for value in body_overlaps):
        raise SystemExit("--body-overlap values must be positive")
    if any(value < 0 for value in fallback_thresholds):
        raise SystemExit("--fallback-tag-threshold values must be nonnegative")
    if args.limit is not None and args.limit < 1:
        raise SystemExit("--limit must be positive")
    if args.query_limit is not None and args.query_limit < 1:
        raise SystemExit("--query-limit must be positive")
    if args.case_chunk_size < 1:
        raise SystemExit("--case-chunk-size must be positive")

    benchmarks = tuple(args.benchmark or BENCHMARKS)
    case_limit = 1 if args.smoke else args.limit
    query_limit = 5 if args.smoke else args.query_limit
    requested_case_ids = frozenset(args.case_id) if args.case_id else None
    catalog = _catalog(args.corpus_version, args.corpus_root, args.ingestion_model)
    selection_path = args.experiment2_selection or (
        args.output_dir.parent
        / "query_to_tag_matching/note_filtering/dense/selected.json"
    )
    if not selection_path.is_file():
        raise SystemExit(
            "Experiment 3 requires Experiment 2 selection: "
            f"{selection_path}"
        )
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    configuration = str(selection.get("configuration", ""))
    if configuration.startswith("lexical_union_dense_"):
        selected_tag_source: Literal["dense", "combined"] = "combined"
        dense_representation = configuration.removeprefix("lexical_union_dense_")
    elif configuration.startswith("dense_"):
        selected_tag_source = "dense"
        dense_representation = configuration.removeprefix("dense_")
    else:
        raise SystemExit(
            "Experiment 3 requires a dense-only or lexical-plus-dense "
            f"Experiment 2 selection; found {configuration!r}"
        )
    if dense_representation not in {"full_path", "level_max"}:
        raise SystemExit(
            f"Unsupported Experiment 2 dense representation: {dense_representation!r}"
        )
    conditions = build_conditions(
        strategies=strategies,
        body_overlaps=body_overlaps,
        fallback_thresholds=fallback_thresholds,
        selected_tag_source=selected_tag_source,
    )
    if any(condition.name == "tags" for condition in conditions):
        conditions = tag_baseline_conditions(selected_tag_source) + tuple(
            condition for condition in conditions if condition.name != "tags"
        )
    if "two_tier" in strategies:
        conditions += build_facet_conditions(
            body_overlaps, selected_tag_source=selected_tag_source
        )
    dense_threshold = float(selection["similarity_threshold"])
    encoder = DenseTextEncoder(
        args.embedding_model,
        device=args.embedding_device,
        model_cache=args.model_cache,
        embedding_cache=args.tag_embedding_cache,
        local_files_only=not args.allow_model_download,
    )
    rows: list[dict[str, Any]] = []
    identities: dict[str, Any] = {}
    cache_records: list[dict[str, Any]] = []
    for benchmark in benchmarks:
        splits: tuple[str | None, ...] = ATANT_SPLITS if benchmark == "atant" else (None,)
        case_dirs: list[Path] = []
        for split in splits:
            condition_rows, loaded, condition_cache_records = run_condition(
                benchmark=benchmark,
                split=split,
                paths=catalog[benchmark],
                conditions=conditions,
                case_limit=case_limit,
                query_limit=query_limit,
                encoder=encoder,
                dense_threshold=dense_threshold,
                dense_representation=dense_representation,
                selected_tag_source=selected_tag_source,
                corpus_version=args.corpus_version,
                ingestion_model=args.ingestion_model,
                case_chunk_size=args.case_chunk_size,
                case_ids=requested_case_ids,
            )
            rows.extend(condition_rows)
            cache_records.extend(condition_cache_records)
            case_dirs.extend(
                path
                for case_id, path in loaded.case_dirs.items()
                if requested_case_ids is None or case_id in requested_case_ids
            )
            print(
                f"completed {benchmark}:{split or 'all'} "
                f"queries={len(condition_rows) // len(conditions)}",
                flush=True,
            )
        identities[benchmark] = _manifest_identity(case_dirs)

    rows.sort(
        key=lambda row: (
            row["benchmark"],
            row["condition"],
            row["split"],
            row["case_id"],
            row["query_id"],
        )
    )
    for row in rows:
        row["ingestion_model"] = args.ingestion_model
    summaries = summarize(rows)
    development_summaries = summarize(
        [row for row in rows if row["evaluation_split"] == "development"]
    )
    evaluation_summaries = summarize(
        [row for row in rows if row["evaluation_split"] == "evaluation"]
    )
    recorded_objective = selection.get("objective")
    selection_objective = args.selection_objective or recorded_objective or "any"
    if selection_objective not in {"any", "every"}:
        raise SystemExit(
            f"Unsupported Experiment 2 selection objective: {selection_objective!r}"
        )
    selected = select_primary_condition(rows, objective=selection_objective)
    for row in summaries:
        row["ingestion_model"] = args.ingestion_model
    for collection in (development_summaries, evaluation_summaries):
        for row in collection:
            row["ingestion_model"] = args.ingestion_model
    changes = paired_changes(rows)
    misses = remaining_any_gold_misses(rows)
    facet_misses = remaining_any_gold_misses(
        rows,
        condition="two_tier_body_o1_facet_if_empty",
    )
    selected_misses = remaining_any_gold_misses(
        rows,
        condition=str(selected["condition"]),
    )
    channel_rows = normalized_candidate_rows(rows)
    query_rows = normalized_query_rows(rows)
    for collection in (
        changes,
        misses,
        facet_misses,
        selected_misses,
        channel_rows,
        query_rows,
    ):
        for row in collection:
            row["ingestion_model"] = args.ingestion_model
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "summary.csv", summaries)
    _write_csv(output_dir / "development_summary.csv", development_summaries)
    _write_csv(output_dir / "evaluation_summary.csv", evaluation_summaries)
    _write_csv(output_dir / "per_query.csv", compact_per_query_rows(rows))
    _write_csv(output_dir / "queries.csv", query_rows)
    _write_csv(output_dir / "channel_candidates.csv", channel_rows)
    _write_csv(output_dir / "paired_changes.csv", changes)
    _write_csv(output_dir / "two_tier_body_o1_any_gold_misses.csv", misses)
    _write_csv(
        output_dir / "two_tier_body_o1_facet_if_empty_any_gold_misses.csv",
        facet_misses,
    )
    _write_csv(output_dir / "selected_any_gold_misses.csv", selected_misses)
    (output_dir / "selected.json").write_text(
        json.dumps({**selected, "ingestion_model": args.ingestion_model}, indent=2)
        + "\n",
        encoding="utf-8",
    )
    _write_summary(output_dir / "summary.md", summaries)
    figure = _write_figure(output_dir, summaries)

    implementation = Path(__file__).resolve()
    manifest = {
        "status": (
            "smoke" if args.smoke else
            "explicit_case_subset" if requested_case_ids else
            "complete"
        ),
        "experiment": "taggraph_tag_text_fusion_v2",
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_head(),
        "implementation_sha256": _sha256(implementation),
        "dependency_sha256": {
            "features.py": _sha256(
                ROOT / "src/methods/tag_graph/retrieval/features.py"
            ),
            "filtering.py": _sha256(
                ROOT / "src/methods/tag_graph/retrieval/filtering.py"
            ),
            "tag_candidates.py": _sha256(
                ROOT / "src/methods/tag_graph/retrieval/tag_candidates.py"
            ),
            "tag_matching.py": _sha256(
                ROOT / "src/methods/tag_graph/retrieval/tag_matching.py"
            ),
            "dense_tag_matching.py": _sha256(
                ROOT / "src/methods/tag_graph/retrieval/dense_tag_matching.py"
            ),
        },
        "corpus_version": args.corpus_version,
        "ingestion_model": args.ingestion_model,
        "benchmarks": benchmarks,
        "conditions": [condition.name for condition in conditions],
        "tag_channel": f"selected_experiment2_{configuration}",
        "selection_objective": selection_objective,
        "tag_ablations": ["lexical", "dense", "combined"],
        "experiment2_selection": {
            "path": str(selection_path),
            "sha256": _sha256(selection_path),
            "configuration": selection["configuration"],
            "similarity_threshold": dense_threshold,
            "dense_representation": dense_representation,
            "selected_tag_source": selected_tag_source,
        },
        "embedding": {
            "model": encoder.model_name,
            "revision": encoder.revision,
            "device": encoder.device,
            "parameter_count": encoder.parameter_count,
            "model_load_seconds": encoder.load_seconds,
            "model_cache": str(encoder.model_cache),
            "tag_embedding_cache": str(encoder.embedding_cache),
            "case_chunk_size": args.case_chunk_size,
            "cache_records": cache_records,
        },
        "body_channel": "morphological_note_body_overlap",
        "body_overlaps": body_overlaps,
        "fallback_tag_thresholds": fallback_thresholds,
        "ranking": False,
        "case_limit": case_limit,
        "query_limit": query_limit,
        "case_ids": sorted(requested_case_ids) if requested_case_ids else None,
        "rows": len(rows),
        "queries": len(query_rows),
        "channel_candidate_sets": len(channel_rows),
        "paired_changes": len(changes),
        "two_tier_body_o1_any_gold_misses": len(misses),
        "two_tier_body_o1_facet_if_empty_any_gold_misses": len(facet_misses),
        "selected_any_gold_misses": len(selected_misses),
        "selected": selected,
        "figure": figure,
        "datasets": {
            benchmark: {
                "path": str(catalog[benchmark].dataset),
                "sha256": _sha256(catalog[benchmark].dataset),
                "corpus": str(catalog[benchmark].corpus),
                "identity": identities[benchmark],
            }
            for benchmark in benchmarks
        },
        "summary": summaries,
    }
    (output_dir / "run.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {output_dir}", flush=True)


if __name__ == "__main__":
    main()
