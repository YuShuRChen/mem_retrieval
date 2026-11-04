"""Cross TagGraph candidate filters with systematic graded filtering tiers."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import statistics
import time
from array import array
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from src.evaluations.tag_graph.retrieval.experiments.baselines import (
    ATANT_SPLITS,
    BENCHMARKS,
    DEFAULT_INGESTION_MODEL,
    INGESTION_MODELS,
    _catalog,
    _load_condition,
)
from src.evaluations.tag_graph.retrieval.experiments.embedding_tag_matching import (
    ALL_MATCHING_LIMIT,
    LEXICAL_CONFIG,
    PreparedCase,
    _evaluation_split,
)
from src.evaluations.tag_graph.retrieval.experiments.filter_compactness_sweep import (
    _condition_sets,
    _git_head,
    _gold_evidence,
    _load_case_units,
    _sha256,
    _unit_body,
    _write_csv,
)
from src.evaluations.tag_graph.retrieval.experiments.graded_filter_scoring import (
    ABSOLUTE_BUDGETS,
    EXACT_BENCHMARKS,
    RETAINED_FRACTIONS,
    _content_query,
    _curve_auc,
    _mean,
    _percentile,
)
from src.evaluations.tag_graph.retrieval.experiments.hierarchy_expansion import (
    build_conditions as graph_conditions,
)
from src.methods.tag_graph.retrieval.compact_filtering import (
    CompactDenseTagIndex,
    idf_body_scores,
)
from src.methods.tag_graph.retrieval.dense_tag_matching import (
    DEFAULT_DENSE_TAG_MODEL,
    DEFAULT_TAG_EMBEDDING_CACHE,
    DenseTextEncoder,
    required_tag_texts,
)
from src.methods.tag_graph.retrieval.features import build_session_features
from src.methods.tag_graph.retrieval.filtering import (
    SessionFilter,
    expand_candidates_by_facet,
    facet_candidate_ids,
    fuse_candidate_channels,
    infer_query_facets,
)
from src.methods.tag_graph.retrieval.graded_filtering import (
    SYSTEMATIC_TIER_STRATEGIES,
    graded_filter_scores,
)
from src.methods.tag_graph.retrieval.hierarchy_expansion import expand_tag_hierarchy
from src.methods.tag_graph.retrieval.neural_ranking import DEFAULT_MODEL_CACHE
from src.methods.tag_graph.retrieval.tag_candidates import (
    build_tag_nodes,
    candidate_sessions,
)
from src.methods.tag_graph.retrieval.tag_matching import rank_tag_matches


ROOT = Path(__file__).resolve().parents[5]
DEFAULT_OUTPUT_DIR = (
    ROOT
    / "artifacts/evaluation_results/reviewer_full/qwen3-small/"
    "tier_filter_matrix"
)
COMPLETENESS_POOL = "compact::current_body_fringe_dense_top96"
MATRIX_SCORE_STRATEGIES = (
    "level_max",
    "full_path",
    "all_signals",
    *SYSTEMATIC_TIER_STRATEGIES,
)


def _core_pool(name: str) -> bool:
    """Keep every prior filtering family while removing dense grid clutter."""
    if name.startswith(("ceiling::", "shared::")):
        return True
    if name.startswith("exp3::"):
        condition = name.rsplit("::", 1)[-1]
        return condition in {
            "tags",
            "union_body_o1",
            "union_body_o2",
            "union_body_o3",
            "intersection_body_o1",
            "adaptive_body_o1_tag_le_0",
            "adaptive_body_o1_tag_le_1",
            "adaptive_body_o1_tag_le_3",
            "two_tier_body_o1_facet_if_le_0",
            "two_tier_body_o1_facet_if_le_1",
            "two_tier_body_o1_facet_if_le_2",
            "two_tier_body_o1_facet_always",
        }
    if name.startswith("exp4::"):
        return True
    if not name.startswith("compact::"):
        return False
    condition = name.split("::", 1)[1]
    if condition == "current_level15_lexical_gated5w":
        return True
    if condition.startswith("current_body_fringe_"):
        return condition.endswith(("top16", "top48", "top96"))
    if condition in {
        "full_path_t15",
        "full_path_t20",
        "full_path_t25",
        "full_path_t30",
        "full_path_t35",
        "specificity_t15",
        "specificity_t20",
        "specificity_t25",
        "specificity_t30",
        "specificity_t35",
        "level_max_t20",
        "level_max_t25",
        "level_max_t30",
        "level_max_t35",
    }:
        return True
    return (
        (condition.startswith("full_path_t20_facet_margin"))
        or (condition.startswith("specificity_t20_facet_margin"))
        or condition
        in {
            "full_path_t15_lexical_all",
            "full_path_t20_lexical_all",
            "specificity_t15_lexical_all",
            "specificity_t20_lexical_all",
        }
    )


def _pipe(values: Iterable[str]) -> str:
    return "|".join(sorted(set(values)))


def _node_candidates(
    index: CompactDenseTagIndex,
    values: np.ndarray,
    threshold: float,
) -> frozenset[str]:
    return frozenset(
        unit_id
        for node, score in zip(index.nodes, values, strict=True)
        if float(score) >= threshold
        for unit_id in node.exact_session_ids
    )


def _seed_nodes(
    index: CompactDenseTagIndex,
    values: np.ndarray,
    threshold: float,
) -> frozenset[str]:
    return frozenset(
        node.node_id
        for node, score in zip(index.nodes, values, strict=True)
        if float(score) >= threshold
    )


def build_candidate_pools(
    *,
    query: str,
    unit_ids: Sequence[str],
    nodes: Sequence[Any],
    features: Mapping[str, Any],
    index: CompactDenseTagIndex,
    query_embedding: np.ndarray,
    lexical_ranked: Sequence[Any],
    idf_scores: Mapping[str, float],
    dense_body_scores: Mapping[str, float],
) -> dict[str, frozenset[str]]:
    """Reproduce the candidate families from filtering Experiments 2--4."""
    full_scores = index.scores(query_embedding, mode="full_path")
    level_scores = index.scores(query_embedding, mode="level_max")
    tag_tracks = {
        "any_full15": (
            _node_candidates(index, full_scores, 0.15),
            _seed_nodes(index, full_scores, 0.15),
        ),
        "every_level15": (
            _node_candidates(index, level_scores, 0.15),
            _seed_nodes(index, level_scores, 0.15),
        ),
    }
    body_filter = SessionFilter(features, normalization="morphological")
    bodies = {
        overlap: body_filter.filter(query, mode="lexical", min_overlap=overlap)
        for overlap in (1, 2, 3)
    }
    facets = facet_candidate_ids(features, infer_query_facets(query))
    lexical = candidate_sessions(lexical_ranked)
    pools: dict[str, frozenset[str]] = {
        "ceiling::all_notes": frozenset(unit_ids),
        "shared::lexical_tags": lexical,
        **{f"shared::body_o{overlap}": ids for overlap, ids in bodies.items()},
    }

    for track, (tag_ids, seed_ids) in tag_tracks.items():
        prefix = f"exp3::{track}"
        pools[f"{prefix}::tags"] = tag_ids
        pools[f"{prefix}::dense_tags"] = tag_ids
        pools[f"{prefix}::lexical_tags"] = lexical
        for overlap, body_ids in bodies.items():
            for strategy in ("body", "union", "intersection", "two_tier"):
                result = fuse_candidate_channels(
                    tag_ids,
                    body_ids,
                    strategy=strategy,
                )
                pools[f"{prefix}::{strategy}_body_o{overlap}"] = (
                    result.candidate_ids
                )
            for maximum in (0, 1, 3):
                result = fuse_candidate_channels(
                    tag_ids,
                    body_ids,
                    strategy="adaptive_fallback",
                    fallback_max_tag_candidates=maximum,
                )
                pools[
                    f"{prefix}::adaptive_body_o{overlap}_tag_le_{maximum}"
                ] = result.candidate_ids

        body_result = fuse_candidate_channels(
            tag_ids, bodies[1], strategy="two_tier"
        )
        tag_result = fuse_candidate_channels(tag_ids, frozenset(), strategy="tags")
        for maximum in (0, 1, 2):
            expanded = expand_candidates_by_facet(
                body_result,
                facets,
                max_base_candidates=maximum,
            )
            pools[f"{prefix}::two_tier_body_o1_facet_if_le_{maximum}"] = (
                expanded.candidate_ids
            )
        pools[f"{prefix}::two_tier_body_o1_facet_always"] = (
            expand_candidates_by_facet(
                body_result, facets, max_base_candidates=None
            ).candidate_ids
        )

        graph_bases = {
            "tags": tag_ids,
            "tags_body_o1": body_result.candidate_ids,
            "tags_facet_le_2": expand_candidates_by_facet(
                tag_result, facets, max_base_candidates=2
            ).candidate_ids,
        }
        for graph in graph_conditions():
            for source, base_ids in graph_bases.items():
                allowed = graph.config is not None and (
                    graph.max_base_candidates is None
                    or len(base_ids) <= graph.max_base_candidates
                )
                added = (
                    expand_tag_hierarchy(nodes, seed_ids, config=graph.config)
                    .candidate_ids
                    .difference(base_ids)
                    if allowed and graph.config is not None
                    else frozenset()
                )
                pools[f"exp4::{track}::{source}__{graph.name}"] = (
                    base_ids | added
                )

    compact = _condition_sets(
        query=query,
        index=index,
        query_embedding=query_embedding,
        lexical_ranked=lexical_ranked,
        body_overlaps=bodies,
        facets=facets,
        idf_scores=idf_scores,
        dense_body_scores=dense_body_scores,
        focused_recovery=False,
    )
    pools.update({f"compact::{name}": ids for name, ids in compact.items()})
    return pools


def _pool_rank_metrics(
    scores: Mapping[str, float],
    *,
    candidates: frozenset[str],
    gold: frozenset[str],
    total_notes: int,
) -> dict[str, Any]:
    """Measure a hard candidate pool followed by a graded tier score."""
    ranked = sorted(candidates, key=lambda unit_id: (-scores[unit_id], unit_id))
    ranks = {unit_id: index + 1 for index, unit_id in enumerate(ranked)}
    retained_gold = gold & candidates
    all_retained = gold <= candidates
    gold_ranks = [ranks[unit_id] for unit_id in retained_gold]
    result: dict[str, Any] = {
        "candidate_notes": len(candidates),
        "candidate_fraction": len(candidates) / total_notes if total_notes else 0.0,
        "pool_any_gold": bool(retained_gold),
        "pool_every_gold": all_retained,
        "pool_gold_recall": len(retained_gold) / len(gold),
        "first_gold_rank": min(gold_ranks) if gold_ranks else total_notes,
        "last_gold_rank": max(gold_ranks) if all_retained else total_notes,
        "last_gold_fraction": (
            max(gold_ranks) / total_notes if all_retained else 1.0
        ),
    }
    if all_retained:
        lowest_gold_score = min(float(scores[unit_id]) for unit_id in gold)
        tie_aware = sum(
            float(scores[unit_id]) >= lowest_gold_score for unit_id in candidates
        )
        result["tie_aware_required_fraction"] = tie_aware / total_notes
    else:
        result["tie_aware_required_fraction"] = 1.0

    for fraction in RETAINED_FRACTIONS:
        limit = min(len(ranked), max(1, math.ceil(total_notes * fraction)))
        selected = frozenset(ranked[:limit])
        retained = selected & gold
        suffix = f"p{int(fraction * 100):03d}"
        result[f"any_gold_{suffix}"] = bool(retained)
        result[f"every_gold_{suffix}"] = gold <= selected
        result[f"gold_recall_{suffix}"] = len(retained) / len(gold)
    for budget in ABSOLUTE_BUDGETS:
        selected = frozenset(ranked[:budget])
        retained = selected & gold
        suffix = f"k{budget:03d}"
        result[f"any_gold_{suffix}"] = bool(retained)
        result[f"every_gold_{suffix}"] = gold <= selected
        result[f"gold_recall_{suffix}"] = len(retained) / len(gold)
    return result


@dataclass
class _Aggregate:
    count: int = 0
    sums: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    required: array = field(default_factory=lambda: array("f"))
    last_ranks: array = field(default_factory=lambda: array("I"))

    def update(self, row: Mapping[str, Any]) -> None:
        self.count += 1
        keys = (
            "candidate_fraction",
            "pool_any_gold",
            "pool_every_gold",
            "pool_gold_recall",
            "tie_aware_required_fraction",
            "last_gold_fraction",
            "first_gold_rank",
        )
        for key in keys:
            self.sums[key] += float(row[key])
        for fraction in RETAINED_FRACTIONS:
            suffix = f"p{int(fraction * 100):03d}"
            for metric in ("any_gold", "every_gold", "gold_recall"):
                key = f"{metric}_{suffix}"
                self.sums[key] += float(row[key])
        for budget in ABSOLUTE_BUDGETS:
            suffix = f"k{budget:03d}"
            for metric in ("any_gold", "every_gold", "gold_recall"):
                key = f"{metric}_{suffix}"
                self.sums[key] += float(row[key])
        self.required.append(float(row["tie_aware_required_fraction"]))
        self.last_ranks.append(int(row["last_gold_rank"]))

    def summary(
        self,
        *,
        scope: str,
        benchmark: str,
        pool: str,
        strategy: str,
    ) -> dict[str, Any]:
        row: dict[str, Any] = {
            "scope": scope,
            "benchmark": benchmark,
            "candidate_pool": pool,
            "strategy": strategy,
            "queries": self.count,
        }
        for key, value in self.sums.items():
            row[f"mean_{key}"] = value / self.count
        required = list(self.required)
        ranks = list(self.last_ranks)
        row["median_required_fraction"] = statistics.median(required)
        row["p95_required_fraction"] = _percentile(required, 0.95)
        row["median_last_gold_rank"] = statistics.median(ranks)
        row["p95_last_gold_rank"] = _percentile(ranks, 0.95)
        curve = {
            f"every_gold_p{int(fraction * 100):03d}": row[
                f"mean_every_gold_p{int(fraction * 100):03d}"
            ]
            for fraction in RETAINED_FRACTIONS
        }
        row["every_gold_curve_auc"] = _curve_auc(curve)
        return row


@dataclass
class _MatrixAggregate:
    pool_names: tuple[str, ...]
    strategy_names: tuple[str, ...]
    count: int = 0
    candidate_fraction: np.ndarray = field(init=False)
    pool_any: np.ndarray = field(init=False)
    pool_every: np.ndarray = field(init=False)
    pool_recall: np.ndarray = field(init=False)
    required: np.ndarray = field(init=False)
    last_fraction: np.ndarray = field(init=False)
    first_rank: np.ndarray = field(init=False)
    any_fraction: np.ndarray = field(init=False)
    every_fraction: np.ndarray = field(init=False)
    recall_fraction: np.ndarray = field(init=False)
    any_budget: np.ndarray = field(init=False)
    every_budget: np.ndarray = field(init=False)
    recall_budget: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        pools = len(self.pool_names)
        strategies = len(self.strategy_names)
        self.candidate_fraction = np.zeros(pools, dtype=np.float64)
        self.pool_any = np.zeros(pools, dtype=np.float64)
        self.pool_every = np.zeros(pools, dtype=np.float64)
        self.pool_recall = np.zeros(pools, dtype=np.float64)
        self.required = np.zeros((strategies, pools), dtype=np.float64)
        self.last_fraction = np.zeros((strategies, pools), dtype=np.float64)
        self.first_rank = np.zeros((strategies, pools), dtype=np.float64)
        fraction_shape = (strategies, pools, len(RETAINED_FRACTIONS))
        budget_shape = (strategies, pools, len(ABSOLUTE_BUDGETS))
        self.any_fraction = np.zeros(fraction_shape, dtype=np.float64)
        self.every_fraction = np.zeros(fraction_shape, dtype=np.float64)
        self.recall_fraction = np.zeros(fraction_shape, dtype=np.float64)
        self.any_budget = np.zeros(budget_shape, dtype=np.float64)
        self.every_budget = np.zeros(budget_shape, dtype=np.float64)
        self.recall_budget = np.zeros(budget_shape, dtype=np.float64)

    def update(
        self,
        *,
        unit_ids: Sequence[str],
        pools: Mapping[str, frozenset[str]],
        scores: Mapping[str, Mapping[str, float]],
        gold: frozenset[str],
    ) -> None:
        total = len(unit_ids)
        positions = {unit_id: index for index, unit_id in enumerate(unit_ids)}
        candidate_matrix = np.zeros(
            (len(self.pool_names), total), dtype=np.int32
        )
        for pool_index, pool_name in enumerate(self.pool_names):
            for unit_id in pools[pool_name]:
                candidate_matrix[pool_index, positions[unit_id]] = 1
        sizes = candidate_matrix.sum(axis=1)
        gold_positions = np.asarray(
            [positions[unit_id] for unit_id in sorted(gold)], dtype=np.int32
        )
        gold_presence = candidate_matrix[:, gold_positions].astype(bool)
        pool_any = gold_presence.any(axis=1)
        pool_every = gold_presence.all(axis=1)
        pool_recall = gold_presence.mean(axis=1)
        self.count += 1
        self.candidate_fraction += sizes / total
        self.pool_any += pool_any
        self.pool_every += pool_every
        self.pool_recall += pool_recall
        ordered_ids = np.asarray(unit_ids, dtype=str)

        for strategy_index, strategy in enumerate(self.strategy_names):
            values = np.asarray(
                [scores[strategy][unit_id] for unit_id in unit_ids],
                dtype=np.float64,
            )
            gold_values = values[gold_positions]
            ranks = np.empty(
                (len(self.pool_names), len(gold_positions)), dtype=np.int32
            )
            tie_counts = np.empty_like(ranks)
            for gold_index, (position, value) in enumerate(
                zip(gold_positions, gold_values, strict=True)
            ):
                better = (values > value) | (
                    (values == value) & (ordered_ids < ordered_ids[position])
                )
                tied_or_better = values >= value
                ranks[:, gold_index] = 1 + candidate_matrix @ better.astype(
                    np.int32
                )
                tie_counts[:, gold_index] = candidate_matrix @ tied_or_better.astype(
                    np.int32
                )
            first = ranks.min(axis=1)
            last = ranks.max(axis=1)
            required_count = tie_counts.max(axis=1)
            required = np.where(pool_every, required_count / total, 1.0)
            self.required[strategy_index] += required
            self.last_fraction[strategy_index] += np.where(
                pool_every, last / total, 1.0
            )
            self.first_rank[strategy_index] += np.where(pool_any, first, total)

            for fraction_index, fraction in enumerate(RETAINED_FRACTIONS):
                limit = max(1, math.ceil(total * fraction))
                reached = gold_presence.T & (ranks.T <= limit)
                self.any_fraction[strategy_index, :, fraction_index] += (
                    reached.any(axis=0)
                )
                self.every_fraction[strategy_index, :, fraction_index] += (
                    reached.all(axis=0)
                )
                self.recall_fraction[strategy_index, :, fraction_index] += (
                    reached.mean(axis=0)
                )
            for budget_index, budget in enumerate(ABSOLUTE_BUDGETS):
                reached = gold_presence.T & (ranks.T <= budget)
                self.any_budget[strategy_index, :, budget_index] += reached.any(
                    axis=0
                )
                self.every_budget[strategy_index, :, budget_index] += reached.all(
                    axis=0
                )
                self.recall_budget[strategy_index, :, budget_index] += reached.mean(
                    axis=0
                )

    def summaries(self, *, scope: str, benchmark: str) -> list[dict[str, Any]]:
        output = []
        for strategy_index, strategy in enumerate(self.strategy_names):
            for pool_index, pool in enumerate(self.pool_names):
                row: dict[str, Any] = {
                    "scope": scope,
                    "benchmark": benchmark,
                    "candidate_pool": pool,
                    "strategy": strategy,
                    "queries": self.count,
                    "mean_candidate_fraction": self.candidate_fraction[pool_index]
                    / self.count,
                    "mean_pool_any_gold": self.pool_any[pool_index] / self.count,
                    "mean_pool_every_gold": self.pool_every[pool_index] / self.count,
                    "mean_pool_gold_recall": self.pool_recall[pool_index]
                    / self.count,
                    "mean_tie_aware_required_fraction": self.required[
                        strategy_index, pool_index
                    ]
                    / self.count,
                    "mean_last_gold_fraction": self.last_fraction[
                        strategy_index, pool_index
                    ]
                    / self.count,
                    "mean_first_gold_rank": self.first_rank[
                        strategy_index, pool_index
                    ]
                    / self.count,
                }
                curve = {}
                for fraction_index, fraction in enumerate(RETAINED_FRACTIONS):
                    suffix = f"p{int(fraction * 100):03d}"
                    for metric, values in (
                        ("any_gold", self.any_fraction),
                        ("every_gold", self.every_fraction),
                        ("gold_recall", self.recall_fraction),
                    ):
                        row[f"mean_{metric}_{suffix}"] = (
                            values[strategy_index, pool_index, fraction_index]
                            / self.count
                        )
                    curve[f"every_gold_{suffix}"] = row[
                        f"mean_every_gold_{suffix}"
                    ]
                for budget_index, budget in enumerate(ABSOLUTE_BUDGETS):
                    suffix = f"k{budget:03d}"
                    for metric, values in (
                        ("any_gold", self.any_budget),
                        ("every_gold", self.every_budget),
                        ("gold_recall", self.recall_budget),
                    ):
                        row[f"mean_{metric}_{suffix}"] = (
                            values[strategy_index, pool_index, budget_index]
                            / self.count
                        )
                row["every_gold_curve_auc"] = _curve_auc(curve)
                output.append(row)
        return output


def _selection_rows(summaries: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    relevant = [
        row
        for row in summaries
        if row["scope"] == "development"
        and row["benchmark"] in EXACT_BENCHMARKS
    ]
    grouped: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in relevant:
        grouped[(str(row["candidate_pool"]), str(row["strategy"]))].append(row)
    output = []
    for (pool, strategy), rows in grouped.items():
        if len({row["benchmark"] for row in rows}) != len(EXACT_BENCHMARKS):
            continue
        output.append(
            {
                "candidate_pool": pool,
                "strategy": strategy,
                "macro_every_gold_curve_auc": _mean(
                    row["every_gold_curve_auc"] for row in rows
                ),
                "macro_mean_required_fraction": _mean(
                    row["mean_tie_aware_required_fraction"] for row in rows
                ),
                "macro_pool_every_gold": _mean(
                    row["mean_pool_every_gold"] for row in rows
                ),
                "macro_candidate_fraction": _mean(
                    row["mean_candidate_fraction"] for row in rows
                ),
                "macro_every_gold_at_20pct": _mean(
                    row["mean_every_gold_p020"] for row in rows
                ),
                "macro_every_gold_at_50pct": _mean(
                    row["mean_every_gold_p050"] for row in rows
                ),
                "macro_every_gold_at_80pct": _mean(
                    row["mean_every_gold_p080"] for row in rows
                ),
            }
        )
    output.sort(
        key=lambda row: (
            -float(row["macro_every_gold_curve_auc"]),
            float(row["macro_mean_required_fraction"]),
            float(row["macro_candidate_fraction"]),
            str(row["candidate_pool"]),
            str(row["strategy"]),
        )
    )
    return output


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", action="append", choices=BENCHMARKS)
    parser.add_argument(
        "--ingestion-model", choices=INGESTION_MODELS, default=DEFAULT_INGESTION_MODEL
    )
    parser.add_argument("--corpus-version", default="main")
    parser.add_argument("--corpus-root", type=Path)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--model", default=DEFAULT_DENSE_TAG_MODEL)
    parser.add_argument("--model-cache", type=Path, default=DEFAULT_MODEL_CACHE)
    parser.add_argument(
        "--embedding-cache", type=Path, default=DEFAULT_TAG_EMBEDDING_CACHE
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--case-chunk-size", type=int, default=25)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--query-limit", type=int)
    parser.add_argument(
        "--pool-set",
        choices=("core", "exhaustive"),
        default="core",
        help="core crosses every filter family; exhaustive retains every compact grid point",
    )
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    benchmarks = tuple(args.benchmark or BENCHMARKS)
    case_limit = 1 if args.smoke else args.limit
    query_limit = 2 if args.smoke else args.query_limit
    catalog = _catalog(args.corpus_version, args.corpus_root, args.ingestion_model)
    encoder = DenseTextEncoder(
        args.model,
        device=args.device,
        batch_size=args.batch_size,
        model_cache=args.model_cache,
        embedding_cache=args.embedding_cache,
        local_files_only=True,
    )
    matrix_aggregates: dict[tuple[str, str], _MatrixAggregate] = {}
    ordered_pool_names: tuple[str, ...] | None = None
    pool_names: set[str] = set()
    started = time.perf_counter()

    for benchmark in benchmarks:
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
            print(f"[{benchmark}:{split}] {len(cases)} cases", flush=True)
            for chunk_start in range(0, len(cases), args.case_chunk_size):
                chunk = cases[chunk_start : chunk_start + args.case_chunk_size]
                prepared: list[PreparedCase] = []
                tag_texts: set[str] = set()
                body_texts: set[str] = set()
                bodies_by_case: dict[str, tuple[str, ...]] = {}
                query_texts: set[str] = set()
                for case in chunk:
                    loaded = _load_case_units(
                        condition=condition, case=case, candidate_unit="note"
                    )
                    bodies = tuple(_unit_body(unit) for unit in loaded.units)
                    bodies_by_case[case.case_id] = bodies
                    body_texts.update(bodies)
                    nodes = build_tag_nodes(
                        build_session_features(loaded.units, include_body=False)
                    )
                    prepared.append(
                        PreparedCase(benchmark, split, condition, case, nodes)
                    )
                    tag_texts.update(required_tag_texts(nodes))
                    for query in condition.queries_by_case.get(case.case_id, ()):
                        query_texts.add(query.question)
                        query_texts.add(_content_query(query.question))

                namespace = (
                    f"{args.corpus_version}-{args.ingestion_model}-{benchmark}-"
                    f"{split}-cases-{chunk_start:05d}"
                )
                tag_cache = encoder.encode_tag_texts(tag_texts, namespace=namespace)
                body_cache = encoder.encode_tag_texts(
                    body_texts, namespace=f"{namespace}-note-bodies"
                )
                ordered_queries = tuple(sorted(query_texts))
                query_matrix, _ = encoder.encode_queries(ordered_queries)
                query_embeddings = {
                    text: query_matrix[index]
                    for index, text in enumerate(ordered_queries)
                }

                for prepared_case in prepared:
                    loaded = _load_case_units(
                        condition=prepared_case.condition,
                        case=prepared_case.case,
                        candidate_unit="note",
                    )
                    features = build_session_features(loaded.units, include_body=True)
                    index = CompactDenseTagIndex.build(
                        prepared_case.nodes,
                        tag_cache.embeddings,
                        total_units=len(loaded.units),
                    )
                    unit_ids = tuple(unit.unit_id for unit in loaded.units)
                    body_matrix = np.stack(
                        [
                            body_cache.embeddings[body]
                            for body in bodies_by_case[prepared_case.case.case_id]
                        ]
                    ).astype(np.float32, copy=False)
                    for query in prepared_case.condition.queries_by_case.get(
                        prepared_case.case.case_id, ()
                    ):
                        evidence = _gold_evidence(
                            benchmark=benchmark,
                            query=query,
                            loaded=loaded,
                            adapter=prepared_case.condition.adapter,
                        )
                        if evidence.status != "evaluable":
                            continue
                        raw_embedding = query_embeddings[query.question]
                        content_embedding = query_embeddings[
                            _content_query(query.question)
                        ]
                        lexical_ranked = rank_tag_matches(
                            query.question,
                            prepared_case.nodes,
                            config=LEXICAL_CONFIG,
                            limit=ALL_MATCHING_LIMIT,
                        )
                        lexical = candidate_sessions(lexical_ranked)
                        idf_scores = idf_body_scores(query.question, features)
                        body_values = body_matrix @ raw_embedding
                        dense_body = {
                            unit_id: float(body_values[position])
                            for position, unit_id in enumerate(unit_ids)
                        }
                        scores = graded_filter_scores(
                            index=index,
                            unit_ids=unit_ids,
                            query=query.question,
                            query_embedding=raw_embedding,
                            content_query_embedding=content_embedding,
                            lexical_ids=lexical,
                            body_idf_scores=idf_scores,
                            body_dense_scores=dense_body,
                        )
                        pools = build_candidate_pools(
                            query=query.question,
                            unit_ids=unit_ids,
                            nodes=prepared_case.nodes,
                            features=features,
                            index=index,
                            query_embedding=raw_embedding,
                            lexical_ranked=lexical_ranked,
                            idf_scores=idf_scores,
                            dense_body_scores=dense_body,
                        )
                        if args.pool_set == "core":
                            pools = {
                                name: ids for name, ids in pools.items() if _core_pool(name)
                            }
                        pool_names.update(pools)
                        current_pool_names = tuple(sorted(pools))
                        if ordered_pool_names is None:
                            ordered_pool_names = current_pool_names
                        elif current_pool_names != ordered_pool_names:
                            raise RuntimeError(
                                "candidate-pool catalog changed between queries"
                            )
                        scope = _evaluation_split(
                            benchmark, split, prepared_case.case.case_id
                        )
                        aggregate_key = (scope, benchmark)
                        if aggregate_key not in matrix_aggregates:
                            matrix_aggregates[aggregate_key] = _MatrixAggregate(
                                ordered_pool_names, MATRIX_SCORE_STRATEGIES
                            )
                        matrix_aggregates[aggregate_key].update(
                            unit_ids=unit_ids,
                            pools=pools,
                            scores=scores,
                            gold=evidence.candidate_units,
                        )
                    del body_matrix
                gc.collect()
                print(
                    f"[{benchmark}:{split}] completed cases "
                    f"{chunk_start + 1}-{min(chunk_start + len(chunk), len(cases))}",
                    flush=True,
                )

    summaries = [
        row
        for (scope, benchmark), aggregate in sorted(matrix_aggregates.items())
        for row in aggregate.summaries(scope=scope, benchmark=benchmark)
    ]
    selection = _selection_rows(summaries)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    _write_csv(output / "summary.csv", summaries)
    _write_csv(output / "development_selection.csv", selection)
    _write_csv(
        output / "condition_catalog.csv",
        [
            {
                "candidate_pool": name,
                "family": name.split("::", 1)[0],
            }
            for name in sorted(pool_names)
        ],
    )
    winner = selection[0] if selection else {}
    (output / "selected.json").write_text(
        json.dumps(
            {
                "candidate_pool": winner.get("candidate_pool"),
                "strategy": winner.get("strategy"),
                "selection_scope": "development",
                "selection_metric": "macro every-gold coverage-curve AUC",
                "tie_breakers": [
                    "macro mean tie-aware required fraction",
                    "macro candidate fraction",
                ],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    completeness_candidates = [
        row for row in selection if row["candidate_pool"] == COMPLETENESS_POOL
    ]
    completeness_winner = (
        completeness_candidates[0] if completeness_candidates else {}
    )
    (output / "selected_completeness.json").write_text(
        json.dumps(
            {
                "candidate_pool": completeness_winner.get("candidate_pool"),
                "strategy": completeness_winner.get("strategy"),
                "selection_scope": "development",
                "selection_metric": "macro every-gold coverage-curve AUC",
                "pool_policy": (
                    "predeclared top-96 dense body-fringe completeness pool"
                ),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (output / "run.json").write_text(
        json.dumps(
            {
                "status": "smoke" if args.smoke else "complete",
                "experiment": "taggraph_tier_filter_matrix_v1",
                "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
                "git_commit": _git_head(),
                "implementation_sha256": _sha256(Path(__file__).resolve()),
                "ingestion_model": args.ingestion_model,
                "benchmarks": benchmarks,
                "candidate_pools": len(pool_names),
                "pool_set": args.pool_set,
                "score_strategies": MATRIX_SCORE_STRATEGIES,
                "candidate_scoring_uses_gold": False,
                "gold_use": "measurement and development selection only",
                "model": args.model,
                "model_revision": encoder.revision,
                "elapsed_seconds": time.perf_counter() - started,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
