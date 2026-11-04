"""Run Experiment 4: test hierarchy expansion after note-level tag filtering.

The experiment consumes either Experiment 2's answerability-first or
completeness-first dense tag selection.  It crosses three controlled candidate
sources (tags, tags plus body, and tags plus gated 5W facets) with explicit
tag-tree relations. Gold labels are consulted only after candidates are built.
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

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
    _git_head,
    _gold_units,
    _load_case_units,
    _manifest_identity,
    _sha256,
)
from src.evaluations.tag_graph.retrieval.experiments.tag_text_fusion import (
    _mean,
    _percentile,
    _pipe,
    _write_csv,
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
    SessionFilter,
    expand_candidates_by_facet,
    facet_candidate_ids,
    fuse_candidate_channels,
    infer_query_facets,
)
from src.methods.tag_graph.retrieval.hierarchy_expansion import (
    HierarchyExpansionConfig,
    HierarchyExpansionResult,
    expand_tag_hierarchy,
)
from src.methods.tag_graph.retrieval.tag_candidates import (
    build_tag_nodes,
    candidate_sessions,
)


ROOT = Path(__file__).resolve().parents[5]
DEFAULT_CORPUS_VERSION = "main"
DEFAULT_OUTPUT_DIR = (
    ROOT
    / "artifacts/evaluation_results/relation_hierarchy_v1/experiments/hierarchy_expansion"
)


@dataclass(frozen=True)
class ExpansionCondition:
    """One graph rule; candidate-source factors are crossed separately."""

    name: str
    config: HierarchyExpansionConfig | None = None
    max_base_candidates: int | None = None


SOURCE_CONDITIONS = ("tags", "tags_body_o1", "tags_facet_le_2")


@dataclass(frozen=True)
class MatrixCondition:
    """One candidate-source and graph-rule combination."""

    name: str
    source: str
    graph: ExpansionCondition


def build_matrix_conditions() -> tuple[MatrixCondition, ...]:
    return tuple(
        MatrixCondition(f"{source}__{graph.name}", source, graph)
        for source in SOURCE_CONDITIONS
        for graph in build_conditions()
    )


def build_conditions() -> tuple[ExpansionCondition, ...]:
    """Return the fixed relation, depth, and breadth-control comparison."""
    return (
        ExpansionCondition("none"),
        ExpansionCondition(
            "parent_exact_h1", HierarchyExpansionConfig("parent_exact", hops=1)
        ),
        ExpansionCondition(
            "parent_exact_h2", HierarchyExpansionConfig("parent_exact", hops=2)
        ),
        ExpansionCondition(
            "siblings_h1", HierarchyExpansionConfig("siblings", hops=1)
        ),
        ExpansionCondition(
            "parent_subtree_h1", HierarchyExpansionConfig("parent_subtree", hops=1)
        ),
        ExpansionCondition(
            "parent_subtree_h2", HierarchyExpansionConfig("parent_subtree", hops=2)
        ),
        ExpansionCondition(
            "descendants", HierarchyExpansionConfig("descendants", hops=1)
        ),
        ExpansionCondition(
            "parent_subtree_h1_cap3",
            HierarchyExpansionConfig(
                "parent_subtree", hops=1, max_relation_units=3
            ),
        ),
        ExpansionCondition(
            "parent_subtree_h1_if_base_le_1",
            HierarchyExpansionConfig("parent_subtree", hops=1),
            max_base_candidates=1,
        ),
    )


def _empty_expansion() -> HierarchyExpansionResult:
    return HierarchyExpansionResult(frozenset(), {}, frozenset(), frozenset())


def _evaluate_result(
    *,
    benchmark: str,
    split: str,
    case: BenchmarkCase,
    query: BenchmarkQuery,
    condition: MatrixCondition,
    base_ids: frozenset[str],
    expansion: HierarchyExpansionResult,
    expansion_applied: bool,
    seed_node_ids: frozenset[str],
    gold: frozenset[str],
    annotation_status: str,
    annotation_details: Sequence[str],
    total_units: int,
    elapsed_seconds: float,
) -> dict[str, Any]:
    evaluable = annotation_status == "evaluable"
    added = expansion.candidate_ids - base_ids if expansion_applied else frozenset()
    selected = base_ids | added
    retained = selected & gold
    base_retained = base_ids & gold
    added_gold = added & gold
    return {
        "benchmark": benchmark,
        "split": split,
        "evaluation_split": _evaluation_split(benchmark, split, case.case_id),
        "condition": condition.name,
        "candidate_source": condition.source,
        "graph_condition": condition.graph.name,
        "relation": condition.graph.config.relation if condition.graph.config else "none",
        "hops": condition.graph.config.hops if condition.graph.config else 0,
        "max_relation_units": (
            condition.graph.config.max_relation_units if condition.graph.config else None
        ),
        "max_base_candidates": condition.graph.max_base_candidates,
        "candidate_unit": "note",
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
        "seed_nodes": len(seed_node_ids),
        "seed_node_ids": _pipe(seed_node_ids),
        "base_candidate_units": len(base_ids),
        "base_candidate_unit_ids": _pipe(base_ids),
        "expansion_applied": expansion_applied,
        "traversed_nodes": len(expansion.traversed_node_ids),
        "skipped_nodes": len(expansion.skipped_node_ids),
        "traversed_node_ids": _pipe(expansion.traversed_node_ids),
        "skipped_node_ids": _pipe(expansion.skipped_node_ids),
        "expansion_candidate_units": len(expansion.candidate_ids),
        "added_candidate_units": len(added),
        "added_candidate_unit_ids": _pipe(added),
        "candidate_units": len(selected),
        "candidate_unit_ids": _pipe(selected),
        "candidate_fraction": len(selected) / total_units if total_units else None,
        "removed_fraction": 1 - len(selected) / total_units if total_units else None,
        "zero_candidates": not selected,
        "any_gold_retained": bool(retained) if evaluable else None,
        "all_gold_retained": gold <= selected if evaluable else None,
        "gold_recall": len(retained) / len(gold) if evaluable and gold else None,
        "any_gold_gain_vs_base": (
            bool(retained) and not bool(base_retained) if evaluable else None
        ),
        "all_gold_gain_vs_base": (
            gold <= selected and not gold <= base_ids if evaluable else None
        ),
        "new_gold_units": len(added_gold) if evaluable else None,
        "retained_gold_unit_ids": _pipe(retained),
        "new_gold_unit_ids": _pipe(added_gold),
        "elapsed_seconds": elapsed_seconds,
    }


def run_condition(
    *,
    benchmark: str,
    split: str | None,
    paths: BenchmarkPaths,
    conditions: Sequence[MatrixCondition],
    case_limit: int | None,
    query_limit: int | None,
    encoder: DenseTextEncoder,
    dense_threshold: float,
    dense_representation: str,
    corpus_version: str,
    ingestion_model: str,
    case_chunk_size: int,
) -> tuple[list[dict[str, Any]], LoadedCondition, list[dict[str, Any]]]:
    loaded_condition = _load_condition(
        benchmark=benchmark,
        split=split,
        paths=paths,
        case_limit=case_limit,
        query_limit=query_limit,
    )
    rows: list[dict[str, Any]] = []
    cache_records: list[dict[str, Any]] = []
    cases = tuple(loaded_condition.cases)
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
            value: query_matrix[index] for index, value in enumerate(ordered_queries)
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
                dense_matches = dense_index.ranked(
                    query_embeddings[query.question],
                    representation=dense_representation,
                    threshold=dense_threshold,
                )
                tag_ids = candidate_sessions(dense_matches)
                body_ids = body_filter.filter(
                    query.question, mode="lexical", min_overlap=1
                )
                tag_result = fuse_candidate_channels(
                    tag_ids, frozenset(), strategy="tags"
                )
                body_result = fuse_candidate_channels(
                    tag_ids, body_ids, strategy="two_tier"
                )
                facet_result = expand_candidates_by_facet(
                    tag_result,
                    facet_candidate_ids(features, infer_query_facets(query.question)),
                    max_base_candidates=2,
                )
                bases = {
                    "tags": tag_result.candidate_ids,
                    "tags_body_o1": body_result.candidate_ids,
                    "tags_facet_le_2": facet_result.candidate_ids,
                }
                seed_node_ids = frozenset(
                    candidate.node.node_id
                    for candidate in dense_matches
                    if candidate.node.exact_session_ids
                )
                matching_elapsed = (
                    time.perf_counter() - started + amortized_query_seconds
                )
                graph_results = {
                    graph.name: (
                        expand_tag_hierarchy(
                            nodes, seed_node_ids, config=graph.config
                        )
                        if graph.config is not None
                        else _empty_expansion()
                    )
                    for graph in build_conditions()
                }
                for condition in conditions:
                    started = time.perf_counter()
                    base_ids = bases[condition.source]
                    graph = condition.graph
                    allowed = (
                        graph.config is not None
                        and (
                            graph.max_base_candidates is None
                            or len(base_ids) <= graph.max_base_candidates
                        )
                    )
                    expansion = graph_results[graph.name] if allowed else _empty_expansion()
                    rows.append(
                        _evaluate_result(
                            benchmark=benchmark,
                            split=split or "all",
                            case=case,
                            query=query,
                            condition=condition,
                            base_ids=base_ids,
                            expansion=expansion,
                            expansion_applied=allowed,
                            seed_node_ids=seed_node_ids,
                            gold=gold,
                            annotation_status=status,
                            annotation_details=details,
                            total_units=len(loaded.units),
                            elapsed_seconds=(
                                matching_elapsed + time.perf_counter() - started
                            ),
                        )
                    )
        del cached, query_matrix, query_embeddings, prepared
        gc.collect()
    return rows, loaded_condition, cache_records


def summarize(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["benchmark"]), str(row["condition"]))].append(row)
    output = []
    for (benchmark, condition), group in sorted(grouped.items()):
        evaluable = [row for row in group if row["evaluable"]]
        counts = [int(row["candidate_units"]) for row in evaluable]
        output.append(
            {
                "benchmark": benchmark,
                "condition": condition,
                "candidate_source": group[0].get("candidate_source", "historical"),
                "graph_condition": group[0].get("graph_condition", condition),
                "relation": group[0]["relation"],
                "hops": group[0]["hops"],
                "max_relation_units": group[0]["max_relation_units"],
                "max_base_candidates": group[0]["max_base_candidates"],
                "candidate_unit": group[0]["candidate_unit"],
                "queries": len(group),
                "evaluable_queries": len(evaluable),
                "any_gold_retained": _mean(
                    row["any_gold_retained"] for row in evaluable
                ),
                "all_gold_retained": _mean(
                    row["all_gold_retained"] for row in evaluable
                ),
                "mean_gold_recall": _mean(row["gold_recall"] for row in evaluable),
                "mean_candidate_units": _mean(counts),
                "median_candidate_units": statistics.median(counts) if counts else None,
                "p95_candidate_units": _percentile(counts, 0.95),
                "mean_candidate_fraction": _mean(
                    row["candidate_fraction"] for row in evaluable
                ),
                "mean_added_candidate_units": _mean(
                    row["added_candidate_units"] for row in evaluable
                ),
                "expansion_rate": _mean(
                    row["expansion_applied"] for row in evaluable
                ),
                "any_gold_gained_vs_base": sum(
                    bool(row["any_gold_gain_vs_base"]) for row in evaluable
                ),
                "all_gold_gained_vs_base": sum(
                    bool(row["all_gold_gain_vs_base"]) for row in evaluable
                ),
                "mean_new_gold_units": _mean(
                    row["new_gold_units"] for row in evaluable
                ),
                "mean_traversed_nodes": _mean(
                    row["traversed_nodes"] for row in evaluable
                ),
                "mean_skipped_nodes": _mean(
                    row["skipped_nodes"] for row in evaluable
                ),
                "mean_query_seconds": _mean(
                    row["elapsed_seconds"] for row in evaluable
                ),
            }
        )
    return output


def paired_changes(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    baseline = {
        (
            row["benchmark"], row["split"], row["case_id"], row["query_id"],
            row.get("candidate_source", "historical"),
        ): row
        for row in rows
        if row.get("graph_condition", row["condition"]) == "none"
    }
    output = []
    for row in rows:
        if row.get("graph_condition", row["condition"]) == "none" or not row["evaluable"]:
            continue
        key = (
            row["benchmark"], row["split"], row["case_id"], row["query_id"],
            row.get("candidate_source", "historical"),
        )
        reference = baseline[key]
        if (
            row["any_gold_retained"] == reference["any_gold_retained"]
            and row["all_gold_retained"] == reference["all_gold_retained"]
        ):
            continue
        output.append(
            {
                "benchmark": row["benchmark"],
                "split": row["split"],
                "condition": row["condition"],
                "case_id": row["case_id"],
                "query_id": row["query_id"],
                "question_type": row["question_type"],
                "question": row["question"],
                "base_any_gold": reference["any_gold_retained"],
                "condition_any_gold": row["any_gold_retained"],
                "base_all_gold": reference["all_gold_retained"],
                "condition_all_gold": row["all_gold_retained"],
                "base_candidates": reference["candidate_units"],
                "condition_candidates": row["candidate_units"],
                "gold_unit_ids": row["gold_unit_ids"],
                "new_gold_unit_ids": row["new_gold_unit_ids"],
                "added_candidate_unit_ids": row["added_candidate_unit_ids"],
                "seed_node_ids": row["seed_node_ids"],
            }
        )
    return output


def normalized_query_rows(
    rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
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
                "annotation_status": row["annotation_status"],
                "annotation_details": row["annotation_details"],
                "gold_unit_ids": row["gold_unit_ids"],
            }
        )
    return output


def compact_per_query_rows(
    rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    normalized = {
        "question",
        "annotation_details",
        "gold_unit_ids",
        "base_candidate_unit_ids",
        "seed_node_ids",
        "candidate_unit_ids",
        "added_candidate_unit_ids",
        "traversed_node_ids",
        "skipped_node_ids",
        "retained_gold_unit_ids",
        "new_gold_unit_ids",
    }
    return [
        {key: value for key, value in row.items() if key not in normalized}
        for row in rows
    ]


def expansion_candidate_rows(
    rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    return [
        {
            "benchmark": row["benchmark"],
            "split": row["split"],
            "case_id": row["case_id"],
            "query_id": row["query_id"],
            "condition": row["condition"],
            "added_candidate_unit_ids": row["added_candidate_unit_ids"],
        }
        for row in rows
        if row.get("graph_condition", row["condition"]) != "none"
        and row["added_candidate_units"]
    ]


def select_condition(
    rows: Sequence[Mapping[str, Any]], *, objective: str
) -> dict[str, Any]:
    """Choose a compact development condition under the declared objective."""
    development = [
        row for row in rows
        if row.get("evaluation_split") == "development" and row["evaluable"]
    ]
    selection_scope = "development"
    if not development:
        # Small smoke/limit runs can contain no development history. This
        # fallback keeps diagnostics runnable and is recorded explicitly.
        development = [row for row in rows if row["evaluable"]]
        selection_scope = "all_limited_rows"
    summaries = summarize(development)
    metric = "any_gold_retained" if objective == "any" else "all_gold_retained"
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in summaries:
        grouped[str(row["condition"])].append(row)
    candidates = []
    for condition, condition_rows in grouped.items():
        candidates.append(
            {
                "condition": condition,
                "candidate_source": condition_rows[0]["candidate_source"],
                "graph_condition": condition_rows[0]["graph_condition"],
                "benchmarks": len(condition_rows),
                "macro_any_gold_retained": statistics.fmean(
                    float(row["any_gold_retained"]) for row in condition_rows
                ),
                "macro_every_gold_retained": statistics.fmean(
                    float(row["all_gold_retained"]) for row in condition_rows
                ),
                "macro_gold_recall": statistics.fmean(
                    float(row["mean_gold_recall"]) for row in condition_rows
                ),
                "macro_candidate_fraction": statistics.fmean(
                    float(row["mean_candidate_fraction"]) for row in condition_rows
                ),
                "development_any_gold_gains": sum(
                    int(row["any_gold_gained_vs_base"]) for row in condition_rows
                ),
                "development_every_gold_gains": sum(
                    int(row["all_gold_gained_vs_base"]) for row in condition_rows
                ),
            }
        )
    if not candidates:
        raise ValueError("no evaluable development rows")
    best = max(
        row[f"macro_{'any' if objective == 'any' else 'every'}_gold_retained"]
        for row in candidates
    )
    eligible = [
        row for row in candidates
        if row[f"macro_{'any' if objective == 'any' else 'every'}_gold_retained"]
        >= best - SELECTION_TOLERANCE
    ]
    selected = min(
        eligible,
        key=lambda row: (
            row["macro_candidate_fraction"],
            row["graph_condition"] != "none",
            -row["macro_gold_recall"],
            row["condition"],
        ),
    )
    graph_candidates = [
        row for row in candidates if row["graph_condition"] != "none"
    ]
    best_graph = max(
        graph_candidates,
        key=lambda row: (
            row[
                "development_any_gold_gains"
                if objective == "any"
                else "development_every_gold_gains"
            ],
            row[f"macro_{'any' if objective == 'any' else 'every'}_gold_retained"],
            row["macro_gold_recall"],
            -row["macro_candidate_fraction"],
        ),
    )
    return {
        **selected,
        "objective": objective,
        "selection_scope": selection_scope,
        "selection_rule": (
            "within 0.5 percentage points of the best macro development "
            f"{objective}-gold coverage, then minimize retained-note fraction"
        ),
        "best_graph_recovery": best_graph,
        "candidates": candidates,
    }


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
        "any_gold_gained_vs_base",
    )
    lines = [
        "# Tag hierarchy expansion",
        "",
        "Conditions cross the selected Experiment 2 note-level tag filter with body, gated 5W, and hierarchy recovery. No final ranking is used.",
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


def _write_figure(output_dir: Path, summaries: Sequence[Mapping[str, Any]]) -> str:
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
        '<text x="20" y="24" font-family="sans-serif" font-size="16">Hierarchy expansion: gold survival versus retained fraction</text>',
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
        radius = 6 if row["condition"] == "none" else 4
        elements.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{radius}" fill="{colors[str(row["benchmark"])]}" opacity="0.72"><title>{label}</title></circle>'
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
        "--condition",
        action="append",
        help="Repeat to select condition names; defaults to the fixed sweep.",
    )
    parser.add_argument("--ingestion-model", choices=INGESTION_MODELS, default=DEFAULT_INGESTION_MODEL)
    parser.add_argument("--corpus-version", default=DEFAULT_CORPUS_VERSION)
    parser.add_argument("--corpus-root", type=Path)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--experiment2-selection", type=Path, required=True)
    parser.add_argument("--selection-objective", choices=("any", "every"), required=True)
    parser.add_argument("--embedding-model", default=DEFAULT_DENSE_TAG_MODEL)
    parser.add_argument("--model-cache", type=Path, default=DEFAULT_MODEL_CACHE)
    parser.add_argument("--tag-embedding-cache", type=Path, default=DEFAULT_TAG_EMBEDDING_CACHE)
    parser.add_argument("--embedding-device", default="cpu")
    parser.add_argument("--case-chunk-size", type=int, default=25)
    parser.add_argument("--allow-model-download", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--query-limit", type=int)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run one case and at most five queries per benchmark condition.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    all_conditions = build_matrix_conditions()
    selected = frozenset(args.condition or ())
    unknown = selected - {condition.name for condition in all_conditions}
    if unknown:
        raise SystemExit(f"unknown conditions: {', '.join(sorted(unknown))}")
    conditions = tuple(
        condition
        for condition in all_conditions
        if not selected or condition.name in selected
    )
    if args.limit is not None and args.limit < 1:
        raise SystemExit("--limit must be positive")
    if args.query_limit is not None and args.query_limit < 1:
        raise SystemExit("--query-limit must be positive")
    if args.case_chunk_size < 1:
        raise SystemExit("--case-chunk-size must be positive")

    selection = json.loads(args.experiment2_selection.read_text(encoding="utf-8"))
    configuration = str(selection.get("configuration", ""))
    if configuration.startswith("lexical_union_dense_"):
        dense_representation = configuration.removeprefix("lexical_union_dense_")
    elif configuration.startswith("dense_"):
        dense_representation = configuration.removeprefix("dense_")
    else:
        raise SystemExit(f"unsupported Experiment 2 selection: {configuration!r}")
    if dense_representation not in {"full_path", "level_max"}:
        raise SystemExit(f"unsupported dense representation: {dense_representation!r}")
    dense_threshold = float(selection["similarity_threshold"])
    encoder = DenseTextEncoder(
        args.embedding_model,
        device=args.embedding_device,
        model_cache=args.model_cache,
        embedding_cache=args.tag_embedding_cache,
        local_files_only=not args.allow_model_download,
    )

    benchmarks = tuple(args.benchmark or BENCHMARKS)
    case_limit = 1 if args.smoke else args.limit
    query_limit = 5 if args.smoke else args.query_limit
    catalog = _catalog(args.corpus_version, args.corpus_root, args.ingestion_model)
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
                corpus_version=args.corpus_version,
                ingestion_model=args.ingestion_model,
                case_chunk_size=args.case_chunk_size,
            )
            rows.extend(condition_rows)
            cache_records.extend(condition_cache_records)
            case_dirs.extend(loaded.case_dirs.values())
            print(
                f"completed {benchmark}:{split or 'all'} "
                f"queries={len(condition_rows) // len(conditions)}",
                flush=True,
            )
        identities[benchmark] = _manifest_identity(case_dirs)

    rows.sort(
        key=lambda row: (
            row["benchmark"], row["condition"], row["split"],
            row["case_id"], row["query_id"],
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
    selected_condition = select_condition(rows, objective=args.selection_objective)
    for row in summaries:
        row["ingestion_model"] = args.ingestion_model
    changes = paired_changes(rows)
    queries = normalized_query_rows(rows)
    expansion_rows = expansion_candidate_rows(rows)
    for collection in (changes, queries, expansion_rows):
        for row in collection:
            row["ingestion_model"] = args.ingestion_model
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "summary.csv", summaries)
    _write_csv(output_dir / "development_summary.csv", development_summaries)
    _write_csv(output_dir / "evaluation_summary.csv", evaluation_summaries)
    _write_csv(output_dir / "per_query.csv", compact_per_query_rows(rows))
    _write_csv(output_dir / "queries.csv", queries)
    _write_csv(output_dir / "hierarchy_candidates.csv", expansion_rows)
    _write_csv(output_dir / "paired_changes.csv", changes)
    _write_summary(output_dir / "summary.md", summaries)
    (output_dir / "selected.json").write_text(
        json.dumps({**selected_condition, "ingestion_model": args.ingestion_model}, indent=2) + "\n",
        encoding="utf-8",
    )
    figure = _write_figure(output_dir, summaries)

    implementation = Path(__file__).resolve()
    manifest = {
        "status": "smoke" if args.smoke else "complete",
        "experiment": "taggraph_hierarchy_expansion_v2",
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_head(),
        "implementation_sha256": _sha256(implementation),
        "dependency_sha256": {
            "features.py": _sha256(ROOT / "src/methods/tag_graph/retrieval/features.py"),
            "filtering.py": _sha256(ROOT / "src/methods/tag_graph/retrieval/filtering.py"),
            "hierarchy_expansion.py": _sha256(ROOT / "src/methods/tag_graph/retrieval/hierarchy_expansion.py"),
            "tag_candidates.py": _sha256(ROOT / "src/methods/tag_graph/retrieval/tag_candidates.py"),
            "tag_matching.py": _sha256(ROOT / "src/methods/tag_graph/retrieval/tag_matching.py"),
        },
        "corpus_version": args.corpus_version,
        "ingestion_model": args.ingestion_model,
        "benchmarks": benchmarks,
        "conditions": [condition.name for condition in conditions],
        "candidate_sources": SOURCE_CONDITIONS,
        "selection_objective": args.selection_objective,
        "selected": selected_condition,
        "experiment2_selection": {
            "path": str(args.experiment2_selection),
            "sha256": _sha256(args.experiment2_selection),
            "configuration": configuration,
            "similarity_threshold": dense_threshold,
            "dense_representation": dense_representation,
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
        "hierarchy_seed": "selected_dense_tag_nodes_with_exact_notes",
        "ranking": False,
        "case_limit": case_limit,
        "query_limit": query_limit,
        "rows": len(rows),
        "queries": len(queries),
        "hierarchy_candidate_sets_with_additions": len(expansion_rows),
        "paired_changes": len(changes),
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
