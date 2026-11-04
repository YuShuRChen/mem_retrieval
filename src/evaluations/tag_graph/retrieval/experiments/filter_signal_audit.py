"""Audit which filter signals admit gold and non-gold notes."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import statistics
import time
from collections import Counter, defaultdict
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
    _pipe,
    _sha256,
    _unit_body,
    _write_csv,
)
from src.methods.tag_graph.retrieval.compact_filtering import (
    CompactDenseTagIndex,
    top_positive_ids,
)
from src.methods.tag_graph.retrieval.dense_tag_matching import (
    DEFAULT_DENSE_TAG_MODEL,
    DEFAULT_TAG_EMBEDDING_CACHE,
    DenseTextEncoder,
    readable_full_path,
    readable_levels,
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
    / "artifacts/evaluation_results/reviewer_full/qwen3-small/"
    "filter_signal_audit"
)
DENSE_THRESHOLD = 0.15
THRESHOLD_ABLATIONS = (0.20, 0.25, 0.30, 0.35)
FRINGE_LIMIT = 96
DENSE_FACETS = ("what", "who", "when", "where", "why", "extra")


def _mean(values: Iterable[float | int | bool]) -> float:
    clean = [float(value) for value in values]
    return statistics.fmean(clean) if clean else 0.0


def _provenance(
    unit_id: str,
    *,
    dense: frozenset[str],
    lexical: frozenset[str],
    facet: frozenset[str],
    recovery: frozenset[str],
) -> str:
    channels = []
    if unit_id in dense:
        channels.append("dense_tag")
    if unit_id in lexical:
        channels.append("lexical_tag")
    if unit_id in facet:
        channels.append("gated_5w")
    if unit_id in recovery:
        channels.append("dense_body_fringe")
    return "+".join(channels) or "unattributed"


def _dense_channels(
    index: CompactDenseTagIndex,
    query_embedding: np.ndarray,
) -> tuple[
    frozenset[str],
    Mapping[str, frozenset[str]],
    Mapping[str, tuple[float, str, str, str]],
    Mapping[float, frozenset[str]],
]:
    selected: set[str] = set()
    by_facet: dict[str, set[str]] = defaultdict(set)
    best_by_unit: dict[str, tuple[float, str, str, str]] = {}
    threshold_ids: dict[float, set[str]] = {
        threshold: set() for threshold in THRESHOLD_ABLATIONS
    }
    for node, matrix in zip(index.nodes, index.level_embeddings, strict=True):
        similarities = matrix @ query_embedding
        best_index = int(np.argmax(similarities))
        score = float(similarities[best_index])
        if score < DENSE_THRESHOLD:
            continue
        unit_ids = node.exact_session_ids
        selected.update(unit_ids)
        by_facet[node.facet].update(unit_ids)
        level = readable_levels(node)[best_index]
        full_path = readable_full_path(node)
        for unit_id in unit_ids:
            previous = best_by_unit.get(unit_id)
            if previous is None or score > previous[0]:
                best_by_unit[unit_id] = (score, node.facet, level, full_path)
        for threshold in THRESHOLD_ABLATIONS:
            if score >= threshold:
                threshold_ids[threshold].update(unit_ids)
    return (
        frozenset(selected),
        {facet: frozenset(ids) for facet, ids in by_facet.items()},
        best_by_unit,
        {
            threshold: frozenset(ids)
            for threshold, ids in threshold_ids.items()
        },
    )


def _counterfactual_row(
    *,
    common: Mapping[str, Any],
    variant: str,
    ablation: str,
    baseline: frozenset[str],
    candidates: frozenset[str],
    gold: frozenset[str],
) -> dict[str, Any]:
    baseline_non_gold = baseline - gold
    candidate_non_gold = candidates - gold
    return {
        **common,
        "variant": variant,
        "ablation": ablation,
        "baseline_candidates": len(baseline),
        "candidates_after_ablation": len(candidates),
        "candidate_notes_removed": len(baseline - candidates),
        "baseline_non_gold": len(baseline_non_gold),
        "non_gold_removed": len(baseline_non_gold - candidate_non_gold),
        "baseline_every_gold": gold <= baseline,
        "every_gold_after_ablation": gold <= candidates,
        "baseline_any_gold": bool(gold & baseline),
        "any_gold_after_ablation": bool(gold & candidates),
        "gold_notes_removed": len((baseline - candidates) & gold),
        "missing_gold_note_ids": _pipe(gold - candidates),
    }


def _summarize_ablation(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(row["scope"], row["benchmark"], row["variant"], row["ablation"])].append(row)
    output = []
    for (scope, benchmark, variant, ablation), group in sorted(groups.items()):
        baseline_successes = sum(bool(row["baseline_every_gold"]) for row in group)
        lost_successes = sum(
            bool(row["baseline_every_gold"])
            and not bool(row["every_gold_after_ablation"])
            for row in group
        )
        output.append(
            {
                "scope": scope,
                "benchmark": benchmark,
                "variant": variant,
                "ablation": ablation,
                "queries": len(group),
                "baseline_every_gold": _mean(
                    row["baseline_every_gold"] for row in group
                ),
                "every_gold_after_ablation": _mean(
                    row["every_gold_after_ablation"] for row in group
                ),
                "any_gold_after_ablation": _mean(
                    row["any_gold_after_ablation"] for row in group
                ),
                "baseline_all_gold_queries_lost": lost_successes,
                "baseline_all_gold_queries": baseline_successes,
                "mean_candidates_before": _mean(
                    row["baseline_candidates"] for row in group
                ),
                "mean_candidates_after": _mean(
                    row["candidates_after_ablation"] for row in group
                ),
                "mean_non_gold_removed": _mean(
                    row["non_gold_removed"] for row in group
                ),
                "total_non_gold_removed": sum(
                    int(row["non_gold_removed"]) for row in group
                ),
                "total_gold_notes_removed": sum(
                    int(row["gold_notes_removed"]) for row in group
                ),
            }
        )
    return output


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", action="append", choices=BENCHMARKS)
    parser.add_argument(
        "--ingestion-model",
        choices=INGESTION_MODELS,
        default=DEFAULT_INGESTION_MODEL,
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
    ablation_rows: list[dict[str, Any]] = []
    provenance_counts: Counter[tuple[str, str, str, str, str]] = Counter()
    level_counts: Counter[tuple[str, str, str, str, str]] = Counter()
    level_examples: dict[tuple[str, str, str, str, str], list[str]] = defaultdict(list)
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
            print(
                f"[{benchmark}:{split}] {len(cases)} cases, "
                f"{sum(len(value) for value in condition.queries_by_case.values())} queries",
                flush=True,
            )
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
                    query_texts.update(
                        query.question
                        for query in condition.queries_by_case.get(case.case_id, ())
                    )

                namespace = (
                    f"{args.corpus_version}-{args.ingestion_model}-{benchmark}-"
                    f"{split}-cases-{chunk_start:05d}"
                )
                cached = encoder.encode_tag_texts(tag_texts, namespace=namespace)
                body_cached = encoder.encode_tag_texts(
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
                    session_filter = SessionFilter(features)
                    index = CompactDenseTagIndex.build(
                        prepared.nodes,
                        cached.embeddings,
                        total_units=len(loaded.units),
                    )
                    unit_ids = tuple(unit.unit_id for unit in loaded.units)
                    body_matrix = np.stack(
                        [
                            body_cached.embeddings[body]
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
                        gold = evidence.candidate_units
                        query_embedding = query_embeddings[query.question]
                        (
                            dense,
                            dense_by_facet,
                            best_dense,
                            dense_thresholds,
                        ) = _dense_channels(index, query_embedding)
                        lexical_ranked = rank_tag_matches(
                            query.question,
                            prepared.nodes,
                            config=LEXICAL_CONFIG,
                            limit=ALL_MATCHING_LIMIT,
                        )
                        lexical = candidate_sessions(lexical_ranked)
                        body_overlap = session_filter.filter(
                            query.question, mode="lexical", min_overlap=1
                        )
                        raw_facets = facet_candidate_ids(
                            features, infer_query_facets(query.question)
                        )
                        facet = (
                            raw_facets
                            if not lexical and not body_overlap
                            else frozenset()
                        )
                        current = dense | lexical | facet
                        body_values = body_matrix @ query_embedding
                        body_scores = {
                            unit_id: float(body_values[index_value])
                            for index_value, unit_id in enumerate(unit_ids)
                        }
                        fringe = body_overlap - current
                        recovery = top_positive_ids(
                            {unit_id: body_scores[unit_id] for unit_id in fringe},
                            FRINGE_LIMIT,
                        )
                        complete = current | recovery
                        scope = _evaluation_split(
                            benchmark, split, prepared.case.case_id
                        )
                        common = {
                            "scope": scope,
                            "benchmark": benchmark,
                            "split": split,
                            "case_id": prepared.case.case_id,
                            "query_id": query.query_id,
                            "question": query.question,
                            "gold_notes": len(gold),
                        }

                        for variant, candidate_ids in (
                            ("current", current),
                            ("completeness_dense_fringe_top96", complete),
                        ):
                            for unit_id in candidate_ids:
                                label = "gold" if unit_id in gold else "non_gold"
                                provenance_counts[
                                    (
                                        scope,
                                        benchmark,
                                        variant,
                                        label,
                                        _provenance(
                                            unit_id,
                                            dense=dense,
                                            lexical=lexical,
                                            facet=facet,
                                            recovery=recovery,
                                        ),
                                    )
                                ] += 1

                        current_ablations = {
                            "none": current,
                            "remove_dense_tag": lexical | facet,
                            "remove_lexical_tag": dense | facet,
                            "remove_gated_5w": dense | lexical,
                        }
                        for facet_name in DENSE_FACETS:
                            remaining_dense: set[str] = set()
                            for other_facet, ids in dense_by_facet.items():
                                if other_facet != facet_name:
                                    remaining_dense.update(ids)
                            current_ablations[f"remove_dense_facet_{facet_name}"] = (
                                frozenset(remaining_dense) | lexical | facet
                            )
                        for threshold, ids in dense_thresholds.items():
                            current_ablations[
                                f"raise_dense_threshold_{threshold:.2f}"
                            ] = ids | lexical | facet
                        for name, candidate_ids in current_ablations.items():
                            ablation_rows.append(
                                _counterfactual_row(
                                    common=common,
                                    variant="current",
                                    ablation=name,
                                    baseline=current,
                                    candidates=candidate_ids,
                                    gold=gold,
                                )
                            )
                        for name, candidate_ids in {
                            "none": complete,
                            "remove_dense_body_fringe": current,
                            "remove_dense_tag": lexical | facet | recovery,
                            "remove_lexical_tag": dense | facet | recovery,
                            "remove_gated_5w": dense | lexical | recovery,
                        }.items():
                            ablation_rows.append(
                                _counterfactual_row(
                                    common=common,
                                    variant="completeness_dense_fringe_top96",
                                    ablation=name,
                                    baseline=complete,
                                    candidates=candidate_ids,
                                    gold=gold,
                                )
                            )

                        for unit_id in dense:
                            best = best_dense.get(unit_id)
                            if best is None:
                                continue
                            _, facet_name, level, full_path = best
                            label = "gold" if unit_id in gold else "non_gold"
                            key = (scope, benchmark, label, facet_name, level)
                            level_counts[key] += 1
                            if len(level_examples[key]) < 3:
                                level_examples[key].append(
                                    f"{prepared.case.case_id}:{query.query_id}:"
                                    f"{unit_id}:{full_path}"
                                )
                    del body_matrix
                gc.collect()
                print(
                    f"[{benchmark}:{split}] completed cases "
                    f"{chunk_start + 1}-{min(chunk_start + len(chunk), len(cases))}",
                    flush=True,
                )

    provenance_rows = [
        {
            "scope": scope,
            "benchmark": benchmark,
            "variant": variant,
            "label": label,
            "provenance": provenance,
            "query_note_pairs": count,
        }
        for (scope, benchmark, variant, label, provenance), count in sorted(
            provenance_counts.items()
        )
    ]
    level_rows = [
        {
            "scope": scope,
            "benchmark": benchmark,
            "label": label,
            "facet": facet,
            "best_level": level,
            "query_note_pairs": count,
            "examples": " | ".join(
                level_examples[(scope, benchmark, label, facet, level)]
            ),
        }
        for (scope, benchmark, label, facet, level), count in sorted(
            level_counts.items(), key=lambda item: (-item[1], item[0])
        )
    ]
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    _write_csv(output / "ablation_per_query.csv", ablation_rows)
    _write_csv(output / "ablation_summary.csv", _summarize_ablation(ablation_rows))
    _write_csv(output / "provenance_summary.csv", provenance_rows)
    _write_csv(output / "dense_best_levels.csv", level_rows)
    (output / "run.json").write_text(
        json.dumps(
            {
                "status": "smoke" if args.smoke else "complete",
                "experiment": "taggraph_filter_signal_audit_v1",
                "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
                "git_commit": _git_head(),
                "implementation_sha256": _sha256(Path(__file__).resolve()),
                "ingestion_model": args.ingestion_model,
                "benchmarks": benchmarks,
                "dense_tag_threshold": DENSE_THRESHOLD,
                "dense_body_fringe_limit": FRINGE_LIMIT,
                "model": args.model,
                "model_revision": encoder.revision,
                "candidate_generation_uses_gold": False,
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
