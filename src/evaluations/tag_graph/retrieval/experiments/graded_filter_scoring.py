"""Compare graded TagGraph filter priors by every-gold coverage curves."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import re
import statistics
import time
from collections import defaultdict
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
    _git_head,
    _gold_evidence,
    _load_case_units,
    _sha256,
    _unit_body,
    _write_csv,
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
from src.methods.tag_graph.retrieval.filtering import filter_tokens
from src.methods.tag_graph.retrieval.graded_filtering import (
    GRADED_FILTER_STRATEGIES,
    graded_filter_scores,
)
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
    "graded_filter_scoring"
)
EXACT_BENCHMARKS = ("locomo", "longmemeval", "longmemeval_s_cleaned")
RETAINED_FRACTIONS = (0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00)
ABSOLUTE_BUDGETS = (5, 10, 20, 50)


def _mean(values: Iterable[float | int | bool]) -> float:
    clean = [float(value) for value in values]
    return statistics.fmean(clean) if clean else 0.0


def _percentile(values: Sequence[float | int], quantile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(value) for value in values)
    index = min(len(ordered) - 1, math.ceil(quantile * len(ordered)) - 1)
    return ordered[max(0, index)]


def _content_query(query: str) -> str:
    allowed = filter_tokens(query)
    ordered = [
        token
        for token in re.findall(r"[a-z0-9]+", query.casefold())
        if token in allowed
    ]
    return " ".join(dict.fromkeys(ordered)) or query


def _rank_metrics(
    scores: Mapping[str, float],
    *,
    gold: frozenset[str],
) -> dict[str, Any]:
    ranked = sorted(scores, key=lambda unit_id: (-scores[unit_id], unit_id))
    total = len(ranked)
    ranks = {unit_id: index + 1 for index, unit_id in enumerate(ranked)}
    gold_ranks = [ranks[unit_id] for unit_id in gold]
    last_gold_rank = max(gold_ranks)
    lowest_gold_score = min(float(scores[unit_id]) for unit_id in gold)
    tie_aware_count = sum(
        float(score) >= lowest_gold_score for score in scores.values()
    )
    result: dict[str, Any] = {
        "last_gold_rank": last_gold_rank,
        "last_gold_fraction": last_gold_rank / total,
        "tie_aware_required_notes": tie_aware_count,
        "tie_aware_required_fraction": tie_aware_count / total,
        "first_gold_rank": min(gold_ranks),
        "mean_gold_rank": _mean(gold_ranks),
    }
    for fraction in RETAINED_FRACTIONS:
        limit = min(total, max(1, math.ceil(total * fraction)))
        selected = frozenset(ranked[:limit])
        retained = selected & gold
        suffix = f"p{int(fraction * 100):03d}"
        result[f"candidate_notes_{suffix}"] = limit
        result[f"any_gold_{suffix}"] = bool(retained)
        result[f"every_gold_{suffix}"] = gold <= selected
        result[f"gold_recall_{suffix}"] = len(retained) / len(gold)
    for limit_value in ABSOLUTE_BUDGETS:
        limit = min(total, limit_value)
        selected = frozenset(ranked[:limit])
        retained = selected & gold
        suffix = f"k{limit_value:03d}"
        result[f"any_gold_{suffix}"] = bool(retained)
        result[f"every_gold_{suffix}"] = gold <= selected
        result[f"gold_recall_{suffix}"] = len(retained) / len(gold)
    return result


def _curve_auc(row: Mapping[str, Any]) -> float:
    previous_x = 0.0
    previous_y = 0.0
    area = 0.0
    for fraction in RETAINED_FRACTIONS:
        suffix = f"p{int(fraction * 100):03d}"
        value = float(row[f"every_gold_{suffix}"])
        area += (value + previous_y) * (fraction - previous_x) / 2
        previous_x = fraction
        previous_y = value
    return area


def _summarize(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(row["scope"], row["benchmark"], row["strategy"])].append(row)
    summaries = []
    for (scope, benchmark, strategy), group in sorted(groups.items()):
        required = [float(row["tie_aware_required_fraction"]) for row in group]
        last_fractions = [float(row["last_gold_fraction"]) for row in group]
        summary: dict[str, Any] = {
            "scope": scope,
            "benchmark": benchmark,
            "strategy": strategy,
            "queries": len(group),
            "mean_required_fraction": _mean(required),
            "median_required_fraction": statistics.median(required),
            "p95_required_fraction": _percentile(required, 0.95),
            "mean_last_gold_fraction": _mean(last_fractions),
            "median_last_gold_rank": statistics.median(
                int(row["last_gold_rank"]) for row in group
            ),
            "p95_last_gold_rank": _percentile(
                [int(row["last_gold_rank"]) for row in group], 0.95
            ),
            "mean_first_gold_rank": _mean(
                int(row["first_gold_rank"]) for row in group
            ),
        }
        aggregate_curve: dict[str, float] = {}
        for fraction in RETAINED_FRACTIONS:
            suffix = f"p{int(fraction * 100):03d}"
            for metric in ("any_gold", "every_gold", "gold_recall"):
                value = _mean(row[f"{metric}_{suffix}"] for row in group)
                summary[f"{metric}_{suffix}"] = value
                if metric == "every_gold":
                    aggregate_curve[f"every_gold_{suffix}"] = value
        for limit in ABSOLUTE_BUDGETS:
            suffix = f"k{limit:03d}"
            for metric in ("any_gold", "every_gold", "gold_recall"):
                summary[f"{metric}_{suffix}"] = _mean(
                    row[f"{metric}_{suffix}"] for row in group
                )
        summary["every_gold_curve_auc"] = _curve_auc(aggregate_curve)
        summaries.append(summary)
    return summaries


def _select(summary: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows = [
        row
        for row in summary
        if row["scope"] == "development"
        and row["benchmark"] in EXACT_BENCHMARKS
    ]
    strategies = sorted({str(row["strategy"]) for row in rows})
    output = []
    for strategy in strategies:
        selected = [row for row in rows if row["strategy"] == strategy]
        if len({row["benchmark"] for row in selected}) != len(EXACT_BENCHMARKS):
            continue
        output.append(
            {
                "strategy": strategy,
                "macro_every_gold_curve_auc": _mean(
                    row["every_gold_curve_auc"] for row in selected
                ),
                "macro_mean_required_fraction": _mean(
                    row["mean_required_fraction"] for row in selected
                ),
                "macro_p95_required_fraction": _mean(
                    row["p95_required_fraction"] for row in selected
                ),
                "macro_every_gold_at_50pct": _mean(
                    row["every_gold_p050"] for row in selected
                ),
                "macro_every_gold_at_80pct": _mean(
                    row["every_gold_p080"] for row in selected
                ),
                "macro_every_gold_at_90pct": _mean(
                    row["every_gold_p090"] for row in selected
                ),
            }
        )
    output.sort(
        key=lambda row: (
            -float(row["macro_every_gold_curve_auc"]),
            float(row["macro_mean_required_fraction"]),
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
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    benchmarks = tuple(args.benchmark or BENCHMARKS)
    case_limit = 1 if args.smoke else args.limit
    query_limit = 3 if args.smoke else args.query_limit
    catalog = _catalog(args.corpus_version, args.corpus_root, args.ingestion_model)
    encoder = DenseTextEncoder(
        args.model,
        device=args.device,
        batch_size=args.batch_size,
        model_cache=args.model_cache,
        embedding_cache=args.embedding_cache,
        local_files_only=True,
    )
    rows: list[dict[str, Any]] = []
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
                prepared_cases: list[PreparedCase] = []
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
                    prepared_cases.append(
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

                for prepared in prepared_cases:
                    loaded = _load_case_units(
                        condition=prepared.condition,
                        case=prepared.case,
                        candidate_unit="note",
                    )
                    features = build_session_features(loaded.units, include_body=True)
                    index = CompactDenseTagIndex.build(
                        prepared.nodes,
                        tag_cache.embeddings,
                        total_units=len(loaded.units),
                    )
                    unit_ids = tuple(unit.unit_id for unit in loaded.units)
                    body_matrix = np.stack(
                        [
                            body_cache.embeddings[body]
                            for body in bodies_by_case[prepared.case.case_id]
                        ]
                    ).astype(np.float32, copy=False)
                    for query in prepared.condition.queries_by_case.get(
                        prepared.case.case_id, ()
                    ):
                        evidence = _gold_evidence(
                            benchmark=benchmark,
                            query=query,
                            loaded=loaded,
                            adapter=prepared.condition.adapter,
                        )
                        if evidence.status != "evaluable":
                            continue
                        raw_embedding = query_embeddings[query.question]
                        content_embedding = query_embeddings[_content_query(query.question)]
                        lexical = candidate_sessions(
                            rank_tag_matches(
                                query.question,
                                prepared.nodes,
                                config=LEXICAL_CONFIG,
                                limit=ALL_MATCHING_LIMIT,
                            )
                        )
                        body_idf = idf_body_scores(query.question, features)
                        body_values = body_matrix @ raw_embedding
                        body_dense = {
                            unit_id: float(body_values[index_value])
                            for index_value, unit_id in enumerate(unit_ids)
                        }
                        strategies = graded_filter_scores(
                            index=index,
                            unit_ids=unit_ids,
                            query=query.question,
                            query_embedding=raw_embedding,
                            content_query_embedding=content_embedding,
                            lexical_ids=lexical,
                            body_idf_scores=body_idf,
                            body_dense_scores=body_dense,
                        )
                        common = {
                            "scope": _evaluation_split(
                                benchmark, split, prepared.case.case_id
                            ),
                            "benchmark": benchmark,
                            "split": split,
                            "case_id": prepared.case.case_id,
                            "query_id": query.query_id,
                            "question_type": query.question_type,
                            "question": query.question,
                            "total_notes": len(unit_ids),
                            "gold_notes": len(evidence.candidate_units),
                        }
                        for strategy, note_scores in strategies.items():
                            rows.append(
                                {
                                    **common,
                                    "strategy": strategy,
                                    **_rank_metrics(
                                        note_scores, gold=evidence.candidate_units
                                    ),
                                }
                            )
                    del body_matrix
                gc.collect()
                print(
                    f"[{benchmark}:{split}] completed cases "
                    f"{chunk_start + 1}-{min(chunk_start + len(chunk), len(cases))}",
                    flush=True,
                )

    summaries = _summarize(rows)
    selection = _select(summaries)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    _write_csv(output / "per_query.csv", rows)
    _write_csv(output / "summary.csv", summaries)
    _write_csv(output / "development_selection.csv", selection)
    selected_strategy = selection[0]["strategy"] if selection else None
    (output / "selected.json").write_text(
        json.dumps(
            {
                "strategy": selected_strategy,
                "selection_scope": "development",
                "selection_metric": "macro every-gold coverage-curve AUC",
                "tie_breaker": "macro mean tie-aware required fraction",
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
                "experiment": "taggraph_graded_filter_scoring_v1",
                "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
                "git_commit": _git_head(),
                "implementation_sha256": _sha256(Path(__file__).resolve()),
                "ingestion_model": args.ingestion_model,
                "benchmarks": benchmarks,
                "strategies": GRADED_FILTER_STRATEGIES,
                "retained_fractions": RETAINED_FRACTIONS,
                "absolute_budgets": ABSOLUTE_BUDGETS,
                "candidate_scoring_uses_gold": False,
                "gold_use": "measurement and development strategy selection only",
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
