"""Evaluate dense query-to-tag filtering as an internal Experiment 2 sweep."""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import statistics
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from src.benchmarks.contracts import BenchmarkCase, BenchmarkQuery
from src.evaluations.tag_graph.retrieval.experiments.baselines import (
    ATANT_SPLITS,
    BENCHMARKS,
    DEFAULT_INGESTION_MODEL,
    INGESTION_MODELS,
    LoadedCondition,
    _catalog,
    _load_condition,
)
from src.evaluations.tag_graph.retrieval.experiments.query_normalization import (
    GoldEvidence,
    LoadedCaseUnits,
    _git_head,
    _gold_evidence,
    _load_case_units,
    _manifest_identity,
    _sha256,
)
from src.methods.tag_graph.retrieval.dense_tag_matching import (
    DEFAULT_DENSE_TAG_MODEL,
    DEFAULT_TAG_EMBEDDING_CACHE,
    DenseTagIndex,
    DenseTagRepresentation,
    DenseTextEncoder,
    readable_full_path,
    required_tag_texts,
)
from src.methods.tag_graph.retrieval.features import build_session_features
from src.methods.tag_graph.retrieval.neural_ranking import DEFAULT_MODEL_CACHE
from src.methods.tag_graph.retrieval.tag_candidates import (
    TagNode,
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
    ROOT
    / "artifacts/evaluation_results/relation_hierarchy_v1/experiments/embedding_tag_matching"
)
DEFAULT_THRESHOLDS = (
    0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60
)
REPRESENTATIONS: tuple[DenseTagRepresentation, ...] = ("full_path", "level_max")
LEXICAL_CONFIG = TAG_MATCHING_CONFIGS["wordnet_specificity"]
ALL_MATCHING_LIMIT = 100_000
DEVELOPMENT_FRACTION = 0.30
SELECTION_TOLERANCE = 0.005
SPLIT_SEED = "taggraph-query-to-tag-embedding-v1"


@dataclass(frozen=True)
class PreparedCase:
    benchmark: str
    split: str
    condition: LoadedCondition
    case: BenchmarkCase
    nodes: tuple[TagNode, ...]


@dataclass(frozen=True)
class QueryDetail:
    evidence_note_ids_by_unit: Mapping[str, tuple[str, ...]]
    evidence_previews_by_unit: Mapping[str, str]
    tag_paths_by_unit: Mapping[str, tuple[str, ...]]
    dense_score_by_representation: Mapping[str, Mapping[str, float | None]]


def _pipe(values: Iterable[str]) -> str:
    return "|".join(sorted(set(values)))


def _mean(values: Iterable[Any]) -> float | None:
    present = [float(value) for value in values if value not in (None, "")]
    return statistics.fmean(present) if present else None


def _evaluation_split(benchmark: str, split: str, case_id: str) -> str:
    digest = hashlib.sha256(
        f"{SPLIT_SEED}\0{benchmark}\0{split}\0{case_id}".encode()
    ).digest()
    return (
        "development"
        if int.from_bytes(digest[:8], "big") / 2**64 < DEVELOPMENT_FRACTION
        else "evaluation"
    )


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


def _candidate_metrics(
    *,
    candidates: frozenset[str],
    evidence: GoldEvidence,
    total_units: int,
) -> dict[str, Any]:
    evaluable = evidence.status == "evaluable"
    retained_units = candidates & evidence.candidate_units
    retained_notes = frozenset(
        note_id
        for note_id, unit_id in evidence.candidate_by_exact_note_id.items()
        if unit_id in candidates
    )
    return {
        "candidate_units": len(candidates),
        "candidate_fraction": len(candidates) / total_units if total_units else None,
        "removed_fraction": 1 - len(candidates) / total_units if total_units else None,
        "zero_candidates": not candidates,
        "retained_gold_units": len(retained_units) if evaluable else None,
        "any_gold_reached": bool(retained_units) if evaluable else None,
        "all_gold_reached": (
            evidence.candidate_units <= candidates if evaluable else None
        ),
        "gold_recall": (
            len(retained_units) / len(evidence.candidate_units)
            if evaluable and evidence.candidate_units
            else None
        ),
        "reachable_exact_evidence_notes": len(retained_notes) if evaluable else None,
        "any_exact_evidence_note_reachable": (
            bool(retained_notes) if evaluable else None
        ),
        "all_exact_evidence_notes_reachable": (
            evidence.exact_note_ids <= retained_notes if evaluable else None
        ),
        "exact_evidence_note_recall": (
            len(retained_notes) / len(evidence.exact_note_ids)
            if evaluable and evidence.exact_note_ids
            else None
        ),
        "retained_gold_unit_ids": _pipe(retained_units),
        "reachable_exact_evidence_note_ids": _pipe(retained_notes),
        "missing_gold_unit_ids": _pipe(evidence.candidate_units - retained_units),
        "missing_exact_evidence_note_ids": _pipe(
            evidence.exact_note_ids - retained_notes
        ),
    }


def _gold_unit_scores(
    index: DenseTagIndex,
    scores: np.ndarray,
    gold_units: frozenset[str],
) -> dict[str, float | None]:
    values: dict[str, float | None] = {}
    for unit_id in gold_units:
        matches = [
            float(score)
            for node, score in zip(index.nodes, scores, strict=True)
            if unit_id in node.exact_session_ids
        ]
        values[unit_id] = max(matches) if matches else None
    return values


def _query_detail(
    *,
    loaded: LoadedCaseUnits,
    evidence: GoldEvidence,
    index: DenseTagIndex,
    scores_by_representation: Mapping[str, np.ndarray],
) -> QueryDetail:
    note_ids_by_unit: dict[str, list[str]] = defaultdict(list)
    for note_id, unit_id in evidence.candidate_by_exact_note_id.items():
        note_ids_by_unit[unit_id].append(note_id)
    previews: dict[str, str] = {}
    for unit in loaded.units:
        if unit.unit_id not in evidence.candidate_units:
            continue
        exact_ids = set(note_ids_by_unit[unit.unit_id])
        selected = []
        for note in unit.notes:
            interaction_id = str(note.metadata.get("interaction_id", ""))
            if note.filename in exact_ids or interaction_id in exact_ids:
                selected.append(note.text.replace("\n", " ")[:600])
        previews[unit.unit_id] = " || ".join(selected)
    tag_paths = {
        unit_id: tuple(
            sorted(
                readable_full_path(node)
                for node in index.nodes
                if unit_id in node.exact_session_ids
            )
        )
        for unit_id in evidence.candidate_units
    }
    return QueryDetail(
        evidence_note_ids_by_unit={
            unit_id: tuple(sorted(note_ids))
            for unit_id, note_ids in note_ids_by_unit.items()
        },
        evidence_previews_by_unit=previews,
        tag_paths_by_unit=tag_paths,
        dense_score_by_representation={
            representation: _gold_unit_scores(
                index, scores, evidence.candidate_units
            )
            for representation, scores in scores_by_representation.items()
        },
    )


def _evaluate_query(
    *,
    prepared: PreparedCase,
    query: BenchmarkQuery,
    loaded: LoadedCaseUnits,
    index: DenseTagIndex,
    query_embedding: np.ndarray,
    thresholds: Sequence[float],
    amortized_query_seconds: float,
) -> tuple[list[dict[str, Any]], QueryDetail]:
    evidence = _gold_evidence(
        benchmark=prepared.benchmark,
        query=query,
        loaded=loaded,
        adapter=prepared.condition.adapter,
    )
    lexical_started = time.perf_counter()
    lexical_ranked = rank_tag_matches(
        query.question,
        prepared.nodes,
        config=LEXICAL_CONFIG,
        limit=ALL_MATCHING_LIMIT,
    )
    lexical_candidates = candidate_sessions(lexical_ranked)
    lexical_seconds = time.perf_counter() - lexical_started
    scores_by_representation: dict[str, np.ndarray] = {}
    scoring_seconds: dict[str, float] = {}
    for representation in REPRESENTATIONS:
        started = time.perf_counter()
        scores_by_representation[representation] = index.scores(
            query_embedding,
            representation=representation,
        )
        scoring_seconds[representation] = time.perf_counter() - started
    detail = _query_detail(
        loaded=loaded,
        evidence=evidence,
        index=index,
        scores_by_representation=scores_by_representation,
    )
    rows: list[dict[str, Any]] = []
    for representation in REPRESENTATIONS:
        scores = scores_by_representation[representation]
        order = np.argsort(-scores, kind="stable") if len(scores) else np.asarray([], dtype=int)
        top_index = int(order[0]) if len(order) else None
        top_tag = index.nodes[top_index].node_id if top_index is not None else ""
        top_score = float(scores[top_index]) if top_index is not None else None
        gold_scores = [
            value
            for value in detail.dense_score_by_representation[representation].values()
            if value is not None
        ]
        for threshold in thresholds:
            dense_ranked = index.ranked(
                query_embedding,
                representation=representation,
                threshold=threshold,
            )
            dense_candidates = candidate_sessions(dense_ranked)
            for channel, candidates in (
                ("dense", dense_candidates),
                ("lexical_union_dense", lexical_candidates | dense_candidates),
            ):
                configuration = f"{channel}_{representation}"
                row = {
                    "benchmark": prepared.benchmark,
                    "split": prepared.split,
                    "evaluation_split": _evaluation_split(
                        prepared.benchmark,
                        prepared.split,
                        prepared.case.case_id,
                    ),
                    "configuration": configuration,
                    "channel": channel,
                    "representation": representation,
                    "similarity_threshold": threshold,
                    "candidate_unit": loaded.candidate_unit,
                    "case_id": prepared.case.case_id,
                    "query_id": query.query_id,
                    "question_type": query.question_type,
                    "question": query.question,
                    "annotation_status": evidence.status,
                    "gold_basis": evidence.basis,
                    "evaluable": evidence.status == "evaluable",
                    "total_units": len(loaded.units),
                    "available_leaf_tags": len(index.nodes),
                    "selected_dense_tags": len(dense_ranked),
                    "lexical_candidate_units": len(lexical_candidates),
                    "dense_candidate_units": len(dense_candidates),
                    "gold_units": (
                        len(evidence.candidate_units)
                        if evidence.status == "evaluable"
                        else None
                    ),
                    "exact_evidence_notes": (
                        len(evidence.exact_note_ids)
                        if evidence.status == "evaluable"
                        else None
                    ),
                    "gold_unit_ids": _pipe(evidence.candidate_units),
                    "exact_evidence_note_ids": _pipe(evidence.exact_note_ids),
                    "lexical_reached_gold_unit_ids": _pipe(
                        evidence.candidate_units & lexical_candidates
                    ),
                    "dense_reached_gold_unit_ids": _pipe(
                        evidence.candidate_units & dense_candidates
                    ),
                    "gold_leaf_tag_count": sum(
                        bool(node.exact_session_ids & evidence.candidate_units)
                        for node in index.nodes
                    ),
                    "max_gold_dense_similarity": max(gold_scores)
                    if gold_scores
                    else None,
                    "top_dense_tag_id": top_tag,
                    "top_dense_similarity": top_score,
                    "top_10_dense_tag_ids": _pipe(
                        index.nodes[int(position)].node_id for position in order[:10]
                    ),
                    "amortized_query_embedding_seconds": amortized_query_seconds,
                    "dense_scoring_seconds": scoring_seconds[representation],
                    "lexical_matching_seconds": lexical_seconds,
                }
                row.update(
                    _candidate_metrics(
                        candidates=candidates,
                        evidence=evidence,
                        total_units=len(loaded.units),
                    )
                )
                rows.append(row)
    return rows, detail


def summarize(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[
        tuple[str, str, float, str], list[Mapping[str, Any]]
    ] = defaultdict(list)
    for scope in ("development", "evaluation", "all"):
        for row in rows:
            if scope != "all" and row["evaluation_split"] != scope:
                continue
            grouped[
                (
                    str(row["configuration"]),
                    str(row["benchmark"]),
                    float(row["similarity_threshold"]),
                    scope,
                )
            ].append(row)
    summaries = []
    for (configuration, benchmark, threshold, scope), group in sorted(grouped.items()):
        evaluable = [row for row in group if row["evaluable"]]
        counts = [int(row["candidate_units"]) for row in evaluable]
        summaries.append(
            {
                "scope": scope,
                "benchmark": benchmark,
                "configuration": configuration,
                "similarity_threshold": threshold,
                "candidate_unit": group[0]["candidate_unit"],
                "queries": len(group),
                "evaluable_queries": len(evaluable),
                "non_evaluable_queries": len(group) - len(evaluable),
                "any_gold_reached": _mean(
                    row["any_gold_reached"] for row in evaluable
                ),
                "all_gold_reached": _mean(
                    row["all_gold_reached"] for row in evaluable
                ),
                "mean_gold_recall": _mean(
                    row["gold_recall"] for row in evaluable
                ),
                "any_exact_evidence_note_reachable": _mean(
                    row["any_exact_evidence_note_reachable"] for row in evaluable
                ),
                "all_exact_evidence_notes_reachable": _mean(
                    row["all_exact_evidence_notes_reachable"] for row in evaluable
                ),
                "mean_exact_evidence_note_recall": _mean(
                    row["exact_evidence_note_recall"] for row in evaluable
                ),
                "mean_candidate_units": _mean(counts),
                "median_candidate_units": (
                    statistics.median(counts) if counts else None
                ),
                "mean_candidate_fraction": _mean(
                    row["candidate_fraction"] for row in evaluable
                ),
                "mean_removed_fraction": _mean(
                    row["removed_fraction"] for row in evaluable
                ),
                "zero_candidate_rate": _mean(
                    row["zero_candidates"] for row in evaluable
                ),
                "mean_selected_dense_tags": _mean(
                    row["selected_dense_tags"] for row in evaluable
                ),
                "mean_query_embedding_seconds": _mean(
                    row["amortized_query_embedding_seconds"] for row in evaluable
                ),
                "mean_dense_scoring_seconds": _mean(
                    row["dense_scoring_seconds"] for row in evaluable
                ),
            }
        )
    return summaries


def select_configurations(
    summaries: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Select answerability-first and completeness-first tag filters."""
    groups: dict[tuple[str, float], list[Mapping[str, Any]]] = defaultdict(list)
    for row in summaries:
        if row["scope"] == "development":
            groups[(str(row["configuration"]), float(row["similarity_threshold"]))].append(row)
    selection_rows = []
    for (configuration, threshold), group in sorted(groups.items()):
        selection_rows.append(
            {
                "configuration": configuration,
                "similarity_threshold": threshold,
                "benchmarks": len(group),
                "macro_any_exact_evidence_note": _mean(
                    row["any_exact_evidence_note_reachable"] for row in group
                ),
                "macro_all_exact_evidence_notes": _mean(
                    row["all_exact_evidence_notes_reachable"] for row in group
                ),
                "macro_exact_evidence_note_recall": _mean(
                    row["mean_exact_evidence_note_recall"] for row in group
                ),
                "macro_candidate_fraction": _mean(
                    row["mean_candidate_fraction"] for row in group
                ),
            }
        )
    if not selection_rows:
        raise ValueError("development split produced no embedding configurations")
    benchmarks = {
        str(row["benchmark"])
        for row in summaries
        if row["scope"] == "development"
    }
    objectives = {
        "any": "any_exact_evidence_note_reachable",
        "every": "all_exact_evidence_notes_reachable",
    }
    selections: dict[str, dict[str, Any]] = {}
    for objective, metric in objectives.items():
        best_by_benchmark = {
            benchmark: max(
                float(row[metric])
                for row in summaries
                if row["scope"] == "development"
                and row["benchmark"] == benchmark
            )
            for benchmark in benchmarks
        }
        per_configuration = {
            (
                str(candidate["configuration"]),
                float(candidate["similarity_threshold"]),
            ): {
                str(row["benchmark"]): float(row[metric])
                for row in summaries
                if row["scope"] == "development"
                and row["configuration"] == candidate["configuration"]
                and float(row["similarity_threshold"])
                == float(candidate["similarity_threshold"])
            }
            for candidate in selection_rows
        }
        near_maximum = [
            row
            for row in selection_rows
            if all(
                per_configuration[
                    (
                        str(row["configuration"]),
                        float(row["similarity_threshold"]),
                    )
                ].get(benchmark, -1.0)
                >= best - SELECTION_TOLERANCE
                for benchmark, best in best_by_benchmark.items()
            )
        ]
        selected = min(
            near_maximum,
            key=lambda row: (
                float(row["macro_candidate_fraction"]),
                -float(row["macro_any_exact_evidence_note"]),
                -float(row["macro_exact_evidence_note_recall"]),
                -float(row["macro_all_exact_evidence_notes"]),
                str(row["configuration"]),
                -float(row["similarity_threshold"]),
            ),
        )
        selected_key = (
            str(selected["configuration"]),
            float(selected["similarity_threshold"]),
        )
        for row in selection_rows:
            key = (
                str(row["configuration"]),
                float(row["similarity_threshold"]),
            )
            row[f"within_0_5_points_of_each_benchmark_best_{objective}"] = (
                row in near_maximum
            )
            row[f"minimum_benchmark_gap_from_best_{objective}"] = min(
                per_configuration[key].get(benchmark, -1.0) - best
                for benchmark, best in best_by_benchmark.items()
            )
            row[f"selected_{objective}"] = key == selected_key
        selections[objective] = {
            key: selected[key]
            for key in (
                "configuration",
                "similarity_threshold",
                "benchmarks",
                "macro_any_exact_evidence_note",
                "macro_all_exact_evidence_notes",
                "macro_exact_evidence_note_recall",
                "macro_candidate_fraction",
            )
        } | {
            "objective": objective,
            "selection_scope": "development",
            "selection_rule": (
                f"remain within 0.5 percentage points of each benchmark's best "
                f"development {objective}-exact-note reachability, then minimize "
                "macro candidate fraction"
            ),
        }
    for row in selection_rows:
        row["selected"] = row["selected_every"]
    return selections, selection_rows


def select_configuration(
    summaries: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compatibility wrapper returning the completeness-first selection."""
    selections, rows = select_configurations(summaries)
    return selections["every"], rows


def _selected_misses(
    *,
    rows: Sequence[Mapping[str, Any]],
    selected: Mapping[str, Any],
    details: Mapping[tuple[str, str, str, str], QueryDetail],
) -> list[dict[str, Any]]:
    configuration = str(selected["configuration"])
    threshold = float(selected["similarity_threshold"])
    representation = (
        configuration.removeprefix("lexical_union_dense_")
        if configuration.startswith("lexical_union_dense_")
        else configuration.removeprefix("dense_")
    )
    misses = []
    for row in rows:
        if (
            row["configuration"] != configuration
            or float(row["similarity_threshold"]) != threshold
            or not row["evaluable"]
            or row["all_exact_evidence_notes_reachable"]
        ):
            continue
        key = (
            str(row["benchmark"]),
            str(row["split"]),
            str(row["case_id"]),
            str(row["query_id"]),
        )
        detail = details[key]
        missing_units = set(str(row["missing_gold_unit_ids"]).split("|")) - {""}
        for unit_id in sorted(missing_units):
            tags = detail.tag_paths_by_unit.get(unit_id, ())
            score = detail.dense_score_by_representation[representation].get(unit_id)
            if not tags:
                classification = "evidence_unit_has_no_leaf_tag"
            elif score is None:
                classification = "evidence_tag_has_no_dense_score"
            elif score < threshold:
                classification = (
                    "gold_tag_below_dense_threshold_and_no_lexical_match"
                    if configuration.startswith("lexical_union_dense_")
                    else "gold_tag_below_dense_threshold"
                )
            else:
                classification = "candidate_mapping_inconsistency"
            misses.append(
                {
                    "benchmark": row["benchmark"],
                    "split": row["split"],
                    "evaluation_split": row["evaluation_split"],
                    "case_id": row["case_id"],
                    "query_id": row["query_id"],
                    "question_type": row["question_type"],
                    "question": row["question"],
                    "query_complete_miss": not row[
                        "any_exact_evidence_note_reachable"
                    ],
                    "missing_evidence_unit_id": unit_id,
                    "missing_exact_evidence_note_ids": _pipe(
                        detail.evidence_note_ids_by_unit.get(unit_id, ())
                    ),
                    "gold_tag_paths": _pipe(tags),
                    "max_gold_dense_similarity": score,
                    "similarity_threshold": threshold,
                    "similarity_margin": (
                        score - threshold if score is not None else None
                    ),
                    "top_dense_tag_id": row["top_dense_tag_id"],
                    "top_dense_similarity": row["top_dense_similarity"],
                    "lexical_candidate_units": row["lexical_candidate_units"],
                    "dense_candidate_units": row["dense_candidate_units"],
                    "combined_candidate_units": row["candidate_units"],
                    "classification": classification,
                    "evidence_note_preview": detail.evidence_previews_by_unit.get(
                        unit_id, ""
                    ),
                }
            )
    return misses


def _write_summary_markdown(
    path: Path,
    *,
    selected: Mapping[str, Any],
    selected_any: Mapping[str, Any] | None = None,
    summaries: Sequence[Mapping[str, Any]],
    misses: Sequence[Mapping[str, Any]],
) -> None:
    chosen = [
        row
        for row in summaries
        if row["configuration"] == selected["configuration"]
        and float(row["similarity_threshold"])
        == float(selected["similarity_threshold"])
        and row["scope"] in {"evaluation", "all"}
    ]
    lines = [
        "# Dense query-to-tag filtering",
        "",
        f"Completeness-first selection: `{selected['configuration']}` at cosine threshold "
        f"`{float(selected['similarity_threshold']):.2f}`.",
        "",
        "Each track requires every benchmark to remain within 0.5 percentage points "
        "of its best development value for that track's objective, then chooses the "
        "smallest macro candidate fraction.",
        "",
        "| Scope | Benchmark | Evaluable | Any exact note | Every exact note | Mean exact-note recall | Mean candidates | Notes kept | Notes removed |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    if selected_any is not None:
        lines[3:3] = [
            "",
            f"Answerability-first selection: `{selected_any['configuration']}` at cosine "
            f"threshold `{float(selected_any['similarity_threshold']):.2f}`.",
        ]
    for row in sorted(chosen, key=lambda item: (item["scope"], item["benchmark"])):
        lines.append(
            f"| {row['scope']} | {row['benchmark']} | {row['evaluable_queries']} | "
            f"{100 * float(row['any_exact_evidence_note_reachable']):.2f}% | "
            f"{100 * float(row['all_exact_evidence_notes_reachable']):.2f}% | "
            f"{100 * float(row['mean_exact_evidence_note_recall']):.2f}% | "
            f"{float(row['mean_candidate_units']):.2f} | "
            f"{100 * float(row['mean_candidate_fraction']):.2f}% | "
            f"{100 * float(row['mean_removed_fraction']):.2f}% |"
        )
    counts = Counter(str(row["classification"]) for row in misses)
    query_keys = {
        (str(row["benchmark"]), str(row["case_id"]), str(row["query_id"]))
        for row in misses
    }
    complete_keys = {
        (str(row["benchmark"]), str(row["case_id"]), str(row["query_id"]))
        for row in misses
        if row["query_complete_miss"] is True
        or str(row["query_complete_miss"]).casefold() == "true"
    }
    by_benchmark = Counter(key[0] for key in query_keys)
    complete_by_benchmark = Counter(key[0] for key in complete_keys)
    lines.extend(["", "## Remaining missing evidence units", ""])
    if not counts:
        lines.append("No exact evidence units are missing under the selected configuration.")
    else:
        lines.extend(["| Classification | Missing units |", "| --- | ---: |"])
        for name, count in sorted(counts.items()):
            lines.append(f"| {name} | {count} |")
        lines.extend(
            [
                "",
                "| Benchmark | Affected queries | Complete misses | Partial misses |",
                "| --- | ---: | ---: | ---: |",
            ]
        )
        for benchmark in sorted(by_benchmark):
            complete = complete_by_benchmark[benchmark]
            lines.append(
                f"| {benchmark} | {by_benchmark[benchmark]} | {complete} | "
                f"{by_benchmark[benchmark] - complete} |"
            )
        margins = [
            float(row["similarity_margin"])
            for row in misses
            if row.get("similarity_margin") not in (None, "")
        ]
        lines.extend(
            [
                "",
                f"{sum(margin >= -0.02 for margin in margins)} of {len(margins)} missing "
                "evidence units are within 0.02 cosine points of the selected threshold; "
                f"{sum(margin >= -0.05 for margin in margins)} are within 0.05 points.",
            ]
        )
    lines.extend(
        [
            "",
            "The completeness-first per-query results are in `per_query_every.csv` "
            "(`per_query.csv` is a compatibility alias); answerability-first results "
            "are in `per_query_any.csv`. Matching selection and miss files use the "
            "same `_every` and `_any` suffixes.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", action="append", choices=BENCHMARKS)
    parser.add_argument(
        "--ingestion-model", choices=INGESTION_MODELS, default=DEFAULT_INGESTION_MODEL
    )
    parser.add_argument("--corpus-version", default=DEFAULT_CORPUS_VERSION)
    parser.add_argument("--corpus-root", type=Path)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--candidate-unit", choices=("note", "session"), default="note"
    )
    parser.add_argument("--model", default=DEFAULT_DENSE_TAG_MODEL)
    parser.add_argument("--model-cache", type=Path, default=DEFAULT_MODEL_CACHE)
    parser.add_argument(
        "--embedding-cache", type=Path, default=DEFAULT_TAG_EMBEDDING_CACHE
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--case-chunk-size", type=int, default=25)
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--threshold", action="append", type=float)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--query-limit", type=int)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    thresholds = tuple(sorted(set(args.threshold or DEFAULT_THRESHOLDS)))
    if not thresholds or any(not -1 <= value <= 1 for value in thresholds):
        raise SystemExit("--threshold values must be cosine similarities in [-1, 1]")
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be positive")
    if args.case_chunk_size < 1:
        raise SystemExit("--case-chunk-size must be positive")
    benchmarks = tuple(args.benchmark or BENCHMARKS)
    case_limit = 1 if args.smoke else args.limit
    query_limit = 5 if args.smoke else args.query_limit
    catalog = _catalog(args.corpus_version, args.corpus_root, args.ingestion_model)

    encoder = DenseTextEncoder(
        args.model,
        device=args.device,
        batch_size=args.batch_size,
        model_cache=args.model_cache,
        embedding_cache=args.embedding_cache,
        local_files_only=not args.allow_download,
    )
    rows: list[dict[str, Any]] = []
    details: dict[tuple[str, str, str, str], QueryDetail] = {}
    identities: dict[str, Any] = {}
    datasets: dict[str, str] = {}
    cache_records: list[dict[str, Any]] = []
    all_query_texts: set[str] = set()
    query_batch_seconds = 0.0
    tag_texts_encoded = 0
    processed_cases = 0
    for benchmark in benchmarks:
        datasets[benchmark] = _sha256(catalog[benchmark].dataset)
        case_dirs: list[Path] = []
        for split_value in ATANT_SPLITS if benchmark == "atant" else (None,):
            condition = _load_condition(
                benchmark=benchmark,
                split=split_value,
                paths=catalog[benchmark],
                case_limit=case_limit,
                query_limit=query_limit,
            )
            split = split_value or "all"
            cases = tuple(condition.cases)
            for chunk_start in range(0, len(cases), args.case_chunk_size):
                chunk = cases[chunk_start : chunk_start + args.case_chunk_size]
                prepared_cases: list[PreparedCase] = []
                tag_texts: set[str] = set()
                query_texts: set[str] = set()
                for case in chunk:
                    loaded = _load_case_units(
                        condition=condition,
                        case=case,
                        candidate_unit=args.candidate_unit,
                    )
                    nodes = build_tag_nodes(
                        build_session_features(loaded.units, include_body=False)
                    )
                    prepared_cases.append(
                        PreparedCase(benchmark, split, condition, case, nodes)
                    )
                    tag_texts.update(required_tag_texts(nodes))
                    query_texts.update(
                        query.question
                        for query in condition.queries_by_case.get(case.case_id, ())
                    )
                    case_dirs.append(condition.case_dirs[case.case_id])
                namespace = (
                    f"{args.corpus_version}-{args.ingestion_model}-{benchmark}-"
                    f"{split}-cases-{chunk_start:05d}"
                )
                cached = encoder.encode_tag_texts(tag_texts, namespace=namespace)
                ordered_queries = tuple(sorted(query_texts))
                query_matrix, chunk_query_seconds = encoder.encode_queries(
                    ordered_queries
                )
                query_batch_seconds += chunk_query_seconds
                all_query_texts.update(ordered_queries)
                tag_texts_encoded += len(tag_texts)
                query_embeddings = {
                    text: query_matrix[index]
                    for index, text in enumerate(ordered_queries)
                }
                amortized_query_seconds = (
                    chunk_query_seconds / len(ordered_queries)
                    if ordered_queries
                    else 0.0
                )
                cache_records.append(
                    {
                        "path": str(cached.cache_path),
                        "hit": cached.cache_hit,
                        "seconds": cached.elapsed_seconds,
                        "bytes": cached.size_bytes,
                        "tag_texts": len(tag_texts),
                    }
                )
                for prepared in prepared_cases:
                    loaded = _load_case_units(
                        condition=prepared.condition,
                        case=prepared.case,
                        candidate_unit=args.candidate_unit,
                    )
                    index = DenseTagIndex.build(prepared.nodes, cached.embeddings)
                    for query in prepared.condition.queries_by_case.get(
                        prepared.case.case_id, ()
                    ):
                        query_rows, detail = _evaluate_query(
                            prepared=prepared,
                            query=query,
                            loaded=loaded,
                            index=index,
                            query_embedding=query_embeddings[query.question],
                            thresholds=thresholds,
                            amortized_query_seconds=amortized_query_seconds,
                        )
                        rows.extend(query_rows)
                        details[
                            (
                                prepared.benchmark,
                                prepared.split,
                                prepared.case.case_id,
                                query.query_id,
                            )
                        ] = detail
                    processed_cases += 1
                print(
                    f"dense tag cases {processed_cases} "
                    f"({benchmark}:{split}, chunk {chunk_start // args.case_chunk_size + 1})",
                    flush=True,
                )
                del cached, query_matrix, query_embeddings, prepared_cases
                gc.collect()
        identities[benchmark] = _manifest_identity(case_dirs)
    warm_query_seconds, warm_query_count = encoder.measure_single_query_latency(
        tuple(sorted(all_query_texts))
    )

    rows.sort(
        key=lambda row: (
            row["benchmark"],
            row["split"],
            row["case_id"],
            row["query_id"],
            row["configuration"],
            row["similarity_threshold"],
        )
    )
    for row in rows:
        row["ingestion_model"] = args.ingestion_model
    summaries = summarize(rows)
    for row in summaries:
        row["ingestion_model"] = args.ingestion_model
    selections, selection_rows = select_configurations(summaries)
    selected = selections["every"]
    for row in selection_rows:
        row["ingestion_model"] = args.ingestion_model
    misses_by_objective = {
        objective: _selected_misses(
            rows=rows, selected=objective_selection, details=details
        )
        for objective, objective_selection in selections.items()
    }
    for objective_misses in misses_by_objective.values():
        for row in objective_misses:
            row["ingestion_model"] = args.ingestion_model
    misses = misses_by_objective["every"]

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    selected_rows_by_objective = {
        objective: [
            row
            for row in rows
            if row["configuration"] == objective_selection["configuration"]
            and float(row["similarity_threshold"])
            == float(objective_selection["similarity_threshold"])
        ]
        for objective, objective_selection in selections.items()
    }
    selected_rows = selected_rows_by_objective["every"]
    _write_csv(output / "per_query.csv", selected_rows)
    _write_csv(output / "per_query_any.csv", selected_rows_by_objective["any"])
    _write_csv(output / "per_query_every.csv", selected_rows_by_objective["every"])
    _write_csv(output / "summary.csv", summaries)
    _write_csv(output / "development_selection.csv", selection_rows)
    _write_csv(output / "selected_misses.csv", misses)
    _write_csv(output / "selected_any_misses.csv", misses_by_objective["any"])
    _write_csv(output / "selected_every_misses.csv", misses_by_objective["every"])
    _write_summary_markdown(
        output / "summary.md",
        selected=selected,
        selected_any=selections["any"],
        summaries=summaries,
        misses=misses,
    )
    (output / "selected.json").write_text(
        json.dumps(selected, indent=2) + "\n", encoding="utf-8"
    )
    for objective, objective_selection in selections.items():
        (output / f"selected_{objective}.json").write_text(
            json.dumps(objective_selection, indent=2) + "\n", encoding="utf-8"
        )
    (output / "selections.json").write_text(
        json.dumps(selections, indent=2) + "\n", encoding="utf-8"
    )
    implementation = Path(__file__).resolve()
    manifest = {
        "status": "smoke" if args.smoke else "complete",
        "experiment": "taggraph_dense_query_to_tag_filtering_v1",
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_head(),
        "implementation_sha256": _sha256(implementation),
        "corpus_version": args.corpus_version,
        "ingestion_model": args.ingestion_model,
        "candidate_unit": args.candidate_unit,
        "benchmarks": benchmarks,
        "thresholds": thresholds,
        "representations": REPRESENTATIONS,
        "lexical_union": LEXICAL_CONFIG.name,
        "development_fraction": DEVELOPMENT_FRACTION,
        "split_seed": SPLIT_SEED,
        "selection_tolerance": SELECTION_TOLERANCE,
        "selection_rules": {
            objective: objective_selection["selection_rule"]
            for objective, objective_selection in selections.items()
        },
        "selections": selections,
        "selected": selected,
        "model": args.model,
        "model_revision": encoder.revision,
        "model_parameters": encoder.parameter_count,
        "device": args.device,
        "batch_size": args.batch_size,
        "case_chunk_size": args.case_chunk_size,
        "model_load_seconds": encoder.load_seconds,
        "tag_embedding_caches": cache_records,
        "all_tag_embedding_caches_hit": all(
            bool(record["hit"]) for record in cache_records
        ),
        "tag_embedding_cache_seconds": sum(
            float(record["seconds"]) for record in cache_records
        ),
        "tag_embedding_cache_bytes": sum(
            int(record["bytes"]) for record in cache_records
        ),
        "tag_texts_encoded_across_chunks": tag_texts_encoded,
        "unique_query_texts": len(all_query_texts),
        "query_batch_seconds": query_batch_seconds,
        "amortized_query_embedding_seconds": (
            query_batch_seconds / len(all_query_texts) if all_query_texts else 0.0
        ),
        "warm_single_query_seconds": warm_query_seconds,
        "warm_single_query_sample": warm_query_count,
        "datasets": datasets,
        "corpus_identities": identities,
        "rows": len(rows),
        "per_query_scope": "selected_configuration",
        "selected_per_query_rows": {
            objective: len(objective_rows)
            for objective, objective_rows in selected_rows_by_objective.items()
        },
        "selected_missing_units": {
            objective: len(objective_misses)
            for objective, objective_misses in misses_by_objective.items()
        },
    }
    (output / "run.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {output}", flush=True)


if __name__ == "__main__":
    main()
