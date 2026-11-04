"""Audit model-agnostic recovery channels for the shared TagGraph filter.

The experiment starts from the fixed high-recall top-96 filtering policy and
adds small, label-free recovery channels.  It reports candidate recall and
candidate fraction only; ranking is deliberately out of scope.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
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
    _condition_sets,
    _git_head,
    _gold_evidence,
    _load_case_units,
    _sha256,
    _unit_body,
    _write_csv,
)
from src.methods.tag_graph.retrieval.compact_filtering import (
    CompactDenseTagIndex,
    conservative_recovery_candidates,
    idf_body_scores,
    top_positive_ids,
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
    facet_candidate_ids,
    infer_query_facets,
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
    / "artifacts/evaluation_results/reviewer_full/qwen3-small/filter_recovery_audit"
)
STANDARD_CONDITION = "standard_top96"
GLOBAL_DENSE_LIMITS = (4, 8, 16, 32, 48, 64, 96, 128)


def recovery_pools(
    *,
    standard: frozenset[str],
    body_overlap: frozenset[str],
    dense_scores: Mapping[str, float],
    idf_scores: Mapping[str, float],
    facets: frozenset[str],
) -> dict[str, frozenset[str]]:
    """Return general recovery candidates without consulting gold labels."""
    output = {
        STANDARD_CONDITION: standard,
        "standard_plus_body_overlap": standard | body_overlap,
        "standard_plus_query_facets": standard | facets,
    }
    for limit in GLOBAL_DENSE_LIMITS:
        dense = top_positive_ids(dense_scores, limit)
        idf = top_positive_ids(idf_scores, limit)
        output[f"standard_plus_global_dense_top{limit}"] = standard | dense
        output[f"standard_plus_body_overlap_global_dense_top{limit}"] = (
            conservative_recovery_candidates(
                standard,
                body_overlap=body_overlap,
                dense_body_scores=dense_scores,
                global_dense_limit=limit,
            )
        )
        output[f"standard_plus_global_idf_dense_top{limit}"] = (
            standard | idf | dense
        )
    return output


def _summaries(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(row["scope"], row["benchmark"], row["condition"])].append(row)
    output = []
    for (scope, benchmark, condition), group in sorted(groups.items()):
        fractions = [float(row["candidate_fraction"]) for row in group]
        output.append(
            {
                "scope": scope,
                "benchmark": benchmark,
                "condition": condition,
                "queries": len(group),
                "any_gold_retained": statistics.fmean(
                    bool(row["any_gold_retained"]) for row in group
                ),
                "every_gold_retained": statistics.fmean(
                    bool(row["every_gold_retained"]) for row in group
                ),
                "mean_gold_recall": statistics.fmean(
                    float(row["gold_recall"]) for row in group
                ),
                "mean_candidate_fraction": statistics.fmean(fractions),
                "median_candidate_fraction": statistics.median(fractions),
            }
        )
    return output


def _pipe(values: Iterable[str]) -> str:
    return "|".join(sorted(set(values)))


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
    benchmarks = tuple(args.benchmark or ("locomo", "longmemeval", "longmemeval_s_cleaned"))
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
    rows: list[dict[str, Any]] = []
    misses: list[dict[str, Any]] = []
    candidate_rows: list[dict[str, Any]] = []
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
                    prepared.append(PreparedCase(benchmark, split, condition, case, nodes))
                    tag_texts.update(required_tag_texts(nodes))
                    query_texts.update(
                        query.question
                        for query in condition.queries_by_case.get(case.case_id, ())
                    )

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
                    session_filter = SessionFilter(features, normalization="morphological")
                    index = CompactDenseTagIndex.build(
                        prepared_case.nodes,
                        tag_cache.embeddings,
                        total_units=len(loaded.units),
                    )
                    unit_ids = tuple(unit.unit_id for unit in loaded.units)
                    bodies = bodies_by_case[prepared_case.case.case_id]
                    body_by_id = dict(zip(unit_ids, bodies, strict=True))
                    body_matrix = np.stack(
                        [body_cache.embeddings[body] for body in bodies]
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
                        query_embedding = query_embeddings[query.question]
                        lexical_ranked = rank_tag_matches(
                            query.question,
                            prepared_case.nodes,
                            config=LEXICAL_CONFIG,
                            limit=ALL_MATCHING_LIMIT,
                        )
                        lexical = candidate_sessions(lexical_ranked)
                        body_overlap = session_filter.filter(
                            query.question, mode="lexical", min_overlap=1
                        )
                        facets = facet_candidate_ids(
                            features, infer_query_facets(query.question)
                        )
                        idf_scores = idf_body_scores(query.question, features)
                        body_values = body_matrix @ query_embedding
                        dense_scores = {
                            unit_id: float(body_values[position])
                            for position, unit_id in enumerate(unit_ids)
                        }
                        compact = _condition_sets(
                            query=query.question,
                            index=index,
                            query_embedding=query_embedding,
                            lexical_ranked=lexical_ranked,
                            body_overlaps={
                                overlap: session_filter.filter(
                                    query.question,
                                    mode="lexical",
                                    min_overlap=overlap,
                                )
                                for overlap in (1, 2, 3)
                            },
                            facets=facets,
                            idf_scores=idf_scores,
                            dense_body_scores=dense_scores,
                            focused_recovery=False,
                        )
                        standard = compact["current_body_fringe_dense_top96"]
                        pools = recovery_pools(
                            standard=standard,
                            body_overlap=body_overlap,
                            dense_scores=dense_scores,
                            idf_scores=idf_scores,
                            facets=facets,
                        )
                        scope = _evaluation_split(
                            benchmark, split, prepared_case.case.case_id
                        )
                        gold = evidence.candidate_units
                        exported_pools = {
                            "standard": pools[STANDARD_CONDITION],
                            "conservative_recovery": pools[
                                "standard_plus_body_overlap_global_dense_top128"
                            ],
                            "all_notes": frozenset(unit_ids),
                        }
                        for policy, candidates in exported_pools.items():
                            candidate_rows.append(
                                {
                                    "benchmark": benchmark,
                                    "split": split,
                                    "evaluation_split": scope,
                                    "case_id": prepared_case.case.case_id,
                                    "query_id": query.query_id,
                                    "policy": policy,
                                    "candidate_unit_ids": _pipe(candidates),
                                    "candidate_notes": len(candidates),
                                    "total_notes": len(unit_ids),
                                    "ingestion_model": args.ingestion_model,
                                }
                            )
                        # Candidate generation is label-free and is required for
                        # downstream QA even when a question has no exact-note
                        # annotation (for example, benchmark abstentions).
                        # Retrieval coverage metrics below remain restricted to
                        # questions with resolvable exact evidence.
                        if evidence.status != "evaluable":
                            continue
                        for name, candidates in pools.items():
                            retained = gold & candidates
                            rows.append(
                                {
                                    "scope": scope,
                                    "benchmark": benchmark,
                                    "split": split,
                                    "case_id": prepared_case.case.case_id,
                                    "query_id": query.query_id,
                                    "question": query.question,
                                    "condition": name,
                                    "total_notes": len(unit_ids),
                                    "candidate_notes": len(candidates),
                                    "candidate_fraction": len(candidates) / len(unit_ids),
                                    "gold_notes": len(gold),
                                    "any_gold_retained": bool(retained),
                                    "every_gold_retained": gold <= candidates,
                                    "gold_recall": len(retained) / len(gold),
                                    "missing_gold_ids": _pipe(gold - candidates),
                                    "ingestion_model": args.ingestion_model,
                                }
                            )

                        if not gold <= standard:
                            global_dense_rank = {
                                unit_id: rank + 1
                                for rank, unit_id in enumerate(
                                    sorted(
                                        dense_scores,
                                        key=lambda value: (-dense_scores[value], value),
                                    )
                                )
                            }
                            level_values = index.scores(
                                query_embedding, mode="level_max"
                            )
                            full_values = index.scores(
                                query_embedding, mode="full_path"
                            )
                            for gold_id in sorted(gold - standard):
                                gold_nodes = [
                                    position
                                    for position, node in enumerate(index.nodes)
                                    if gold_id in node.exact_session_ids
                                ]
                                misses.append(
                                    {
                                        "scope": scope,
                                        "benchmark": benchmark,
                                        "split": split,
                                        "case_id": prepared_case.case.case_id,
                                        "query_id": query.query_id,
                                        "question": query.question,
                                        "missing_gold_id": gold_id,
                                        "total_notes": len(unit_ids),
                                        "in_lexical_tag_candidates": gold_id in lexical,
                                        "in_body_overlap": gold_id in body_overlap,
                                        "in_query_facets": gold_id in facets,
                                        "body_idf_score": idf_scores[gold_id],
                                        "body_dense_score": dense_scores[gold_id],
                                        "global_dense_rank": global_dense_rank[gold_id],
                                        "maximum_level_score": max(
                                            (float(level_values[p]) for p in gold_nodes),
                                            default=-1.0,
                                        ),
                                        "maximum_full_path_score": max(
                                            (float(full_values[p]) for p in gold_nodes),
                                            default=-1.0,
                                        ),
                                        "recovered_by": _pipe(
                                            name
                                            for name, candidates in pools.items()
                                            if gold_id in candidates
                                        ),
                                        "body_preview": body_by_id[gold_id][:500],
                                        "ingestion_model": args.ingestion_model,
                                    }
                                )
                    del body_matrix
                gc.collect()
                print(
                    f"[{benchmark}:{split}] completed cases {chunk_start + 1}-"
                    f"{min(chunk_start + len(chunk), len(cases))}",
                    flush=True,
                )

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    _write_csv(output / "per_query.csv", rows)
    _write_csv(output / "summary.csv", _summaries(rows))
    _write_csv(output / "standard_misses.csv", misses)
    _write_csv(output / "candidate_sets.csv", candidate_rows)
    (output / "run.json").write_text(
        json.dumps(
            {
                "status": "smoke" if args.smoke else "complete",
                "experiment": "taggraph_filter_recovery_audit_v1",
                "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
                "git_commit": _git_head(),
                "implementation_sha256": _sha256(Path(__file__).resolve()),
                "ingestion_model": args.ingestion_model,
                "benchmarks": benchmarks,
                "conditions": sorted({row["condition"] for row in rows}),
                "candidate_scoring_uses_gold": False,
                "gold_use": "measurement only",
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
