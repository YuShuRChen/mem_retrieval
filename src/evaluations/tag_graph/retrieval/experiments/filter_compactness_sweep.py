"""Sweep compact TagGraph filters with all-gold retention as the constraint."""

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
from src.evaluations.tag_graph.retrieval.experiments.query_normalization import (
    _git_head,
    _gold_evidence,
    _load_case_units,
    _sha256,
)
from src.methods.tag_graph.retrieval.compact_filtering import (
    CompactDenseTagIndex,
    body_fringe_recovery_candidates,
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
    / "artifacts/evaluation_results/reviewer_full/qwen3-small/"
    "filter_compactness_sweep"
)
EXACT_BENCHMARKS = ("locomo", "longmemeval", "longmemeval_s_cleaned")
THRESHOLDS = (0.15, 0.20, 0.25, 0.30, 0.35)
FACET_MARGINS = (0.05, 0.10, 0.20)
RECOVERY_LIMITS = (4, 8, 16)
FRINGE_RECOVERY_LIMITS = (1, 2, 4, 8, 16, 32, 48, 64, 96, 128)
CONFIDENCE_GATES = (0.45, 0.55, 0.65)


def _mean(values: Iterable[float | int | bool | None]) -> float | None:
    clean = [float(value) for value in values if value is not None]
    return statistics.fmean(clean) if clean else None


def _pipe(values: Iterable[str]) -> str:
    return "|".join(sorted(set(values)))


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _unit_body(unit: Any) -> str:
    bodies = []
    for note in unit.notes:
        _, separator, body = note.text.partition("\n")
        bodies.append(body if separator else note.text)
    return "\n".join(bodies)


def _candidate_metrics(
    candidates: frozenset[str],
    *,
    gold: frozenset[str],
    evaluable: bool,
    total: int,
) -> dict[str, Any]:
    retained = candidates & gold
    return {
        "candidate_notes": len(candidates),
        "candidate_fraction": len(candidates) / total if total else None,
        "removed_fraction": 1 - len(candidates) / total if total else None,
        "unannotated_survivors": len(candidates - gold) if evaluable else None,
        "zero_candidates": not candidates,
        "any_gold_retained": bool(retained) if evaluable else None,
        "every_gold_retained": gold <= candidates if evaluable else None,
        "gold_recall": len(retained) / len(gold) if evaluable and gold else None,
        "retained_gold_note_ids": _pipe(retained),
        "missing_gold_note_ids": _pipe(gold - retained),
    }


def _condition_sets(
    *,
    query: str,
    index: CompactDenseTagIndex,
    query_embedding: np.ndarray,
    lexical_ranked: Sequence[Any],
    body_overlaps: Mapping[int, frozenset[str]],
    facets: frozenset[str],
    idf_scores: Mapping[str, float],
    dense_body_scores: Mapping[str, float],
    focused_recovery: bool = False,
) -> dict[str, frozenset[str]]:
    scores = {
        mode: index.scores(query_embedding, mode=mode)
        for mode in ("full_path", "level_max", "specificity")
    }
    lexical_all = candidate_sessions(lexical_ranked)
    body_overlap = body_overlaps[1]
    baseline = set(
        index.candidates(scores["level_max"], threshold=0.15)
    ) | set(lexical_all)
    if not lexical_all and not body_overlap:
        baseline.update(facets)
    candidates: dict[str, frozenset[str]] = {
        "current_level15_lexical_gated5w": frozenset(baseline)
    }
    for overlap, body_ids in sorted(body_overlaps.items()):
        candidates[f"current_level15_lexical_body_o{overlap}"] = frozenset(
            baseline | set(body_ids)
        )
    body_fringe = body_overlaps[1] - frozenset(baseline)
    fringe_idf_scores = {
        unit_id: idf_scores[unit_id] for unit_id in body_fringe
    }
    fringe_dense_scores = {
        unit_id: dense_body_scores[unit_id] for unit_id in body_fringe
    }
    for limit in FRINGE_RECOVERY_LIMITS:
        idf_fringe = top_positive_ids(fringe_idf_scores, limit)
        dense_fringe = top_positive_ids(fringe_dense_scores, limit)
        candidates[f"current_body_fringe_idf_top{limit}"] = frozenset(
            baseline | set(idf_fringe)
        )
        candidates[f"current_body_fringe_dense_top{limit}"] = (
            body_fringe_recovery_candidates(
                frozenset(baseline),
                body_overlap=body_overlap,
                dense_body_scores=dense_body_scores,
                limit=limit,
            )
        )
        candidates[f"current_body_fringe_idf_dense_top{limit}"] = frozenset(
            baseline | set(idf_fringe) | set(dense_fringe)
        )
    modes = ("full_path", "specificity") if focused_recovery else (
        "full_path",
        "level_max",
        "specificity",
    )
    thresholds = (0.15, 0.20) if focused_recovery else THRESHOLDS
    for mode in modes:
        for threshold in thresholds:
            if mode == "level_max" and threshold == 0.15:
                continue
            name = f"{mode}_t{int(threshold * 100):02d}"
            candidates[name] = index.candidates(
                scores[mode], threshold=threshold
            )
    for mode in ("full_path", "specificity"):
        margin_thresholds = (0.15,) if focused_recovery else (0.15, 0.20, 0.25)
        for threshold in margin_thresholds:
            for margin in FACET_MARGINS:
                name = (
                    f"{mode}_t{int(threshold * 100):02d}_"
                    f"facet_margin{int(margin * 100):02d}"
                )
                candidates[name] = index.candidates(
                    scores[mode],
                    threshold=threshold,
                    facet_margin=margin,
                )
    for threshold in ((0.15,) if focused_recovery else (0.15, 0.20)):
        for margin in (0.10, 0.20):
            name = (
                f"specificity_t{int(threshold * 100):02d}_"
                f"facet_margin{int(margin * 100):02d}_query_facets"
            )
            candidates[name] = index.candidates(
                scores["specificity"],
                threshold=threshold,
                facet_margin=margin,
                query=query,
                inferred_facets_only=True,
            )

    compact_base_names = tuple(
        name for name in candidates if not name.startswith("current_")
    )
    for base_name in compact_base_names:
        base = candidates[base_name]
        lexical_union = base | lexical_all
        candidates[f"{base_name}_lexical_all"] = lexical_union
        gated = set(lexical_union)
        if not lexical_all and not body_overlap:
            gated.update(facets)
        candidates[f"{base_name}_lexical_gated5w"] = frozenset(gated)
        if focused_recovery and base_name in {"full_path_t15", "specificity_t15"}:
            for overlap, body_ids in sorted(body_overlaps.items()):
                candidates[f"{base_name}_lexical_body_o{overlap}"] = (
                    lexical_union | body_ids
                )

    compact_names = (
        (
            "full_path_t15",
            "full_path_t20",
            "specificity_t15",
            "specificity_t20",
        )
        if focused_recovery
        else (
            "full_path_t25",
            "specificity_t20_facet_margin10",
            "specificity_t20_facet_margin20",
            "specificity_t25_facet_margin20",
        )
    )
    lexical_budgets = {
        limit: candidate_sessions(lexical_ranked[:limit]) for limit in (5, 10)
    }
    idf_recovery = {
        limit: top_positive_ids(idf_scores, limit) for limit in RECOVERY_LIMITS
    }
    dense_body = {
        limit: top_positive_ids(dense_body_scores, limit)
        for limit in RECOVERY_LIMITS
    }
    top_full_score = (
        float(np.max(scores["full_path"])) if len(scores["full_path"]) else -1.0
    )
    for base_name in compact_names:
        base = candidates[base_name]
        for limit, recovery in lexical_budgets.items():
            candidates[f"{base_name}_lexical_top{limit}"] = base | recovery
        for limit in RECOVERY_LIMITS:
            candidates[f"{base_name}_idf_top{limit}"] = base | idf_recovery[limit]
            candidates[f"{base_name}_body_dense_top{limit}"] = (
                base | dense_body[limit]
            )
        for limit in (4, 8):
            recovered = base | idf_recovery[limit] | dense_body[limit]
            recovered_name = f"{base_name}_idf_dense_top{limit}"
            candidates[recovered_name] = recovered
            for confidence in CONFIDENCE_GATES:
                name = f"adaptive_{recovered_name}_conf{int(confidence * 100):02d}"
                candidates[name] = (
                    recovered
                    if recovered and top_full_score >= confidence
                    else frozenset(baseline)
                )
    return candidates


def _summarize(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(row["evaluation_split"], row["benchmark"], row["condition"])].append(row)
    output = []
    for (scope, benchmark, condition), group in sorted(groups.items()):
        evaluable = [row for row in group if row["evaluable"]]
        counts = [int(row["candidate_notes"]) for row in evaluable]
        output.append(
            {
                "scope": scope,
                "benchmark": benchmark,
                "condition": condition,
                "queries": len(group),
                "evaluable_queries": len(evaluable),
                "any_gold_retained": _mean(
                    row["any_gold_retained"] for row in evaluable
                ),
                "every_gold_retained": _mean(
                    row["every_gold_retained"] for row in evaluable
                ),
                "mean_gold_recall": _mean(row["gold_recall"] for row in evaluable),
                "mean_candidate_notes": _mean(counts),
                "median_candidate_notes": statistics.median(counts) if counts else None,
                "p95_candidate_notes": (
                    float(sorted(counts)[min(len(counts) - 1, int(0.95 * len(counts)))])
                    if counts
                    else None
                ),
                "mean_candidate_fraction": _mean(
                    row["candidate_fraction"] for row in evaluable
                ),
                "mean_unannotated_survivors": _mean(
                    row["unannotated_survivors"] for row in evaluable
                ),
                "zero_candidate_rate": _mean(
                    row["zero_candidates"] for row in evaluable
                ),
            }
        )
    return output


def _select(
    summary: Sequence[Mapping[str, Any]],
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    development = [row for row in summary if row["scope"] == "development"]
    selection_scope = "development"
    if not development:
        development = [row for row in summary if row["scope"] == "evaluation"]
        selection_scope = "evaluation-smoke-fallback"
    conditions = sorted({str(row["condition"]) for row in development})
    by_key = {
        (str(row["condition"]), str(row["benchmark"])): row
        for row in development
    }
    present_benchmarks = {
        str(row["benchmark"])
        for row in development
        if row["condition"] == "current_level15_lexical_gated5w"
        and int(row["evaluable_queries"]) > 0
    }
    exact_benchmarks = tuple(
        benchmark for benchmark in EXACT_BENCHMARKS if benchmark in present_benchmarks
    )
    if not exact_benchmarks:
        exact_benchmarks = tuple(sorted(present_benchmarks))
    if not exact_benchmarks:
        raise ValueError("no evaluable benchmark rows are available for selection")
    baseline = {
        benchmark: float(
            by_key[("current_level15_lexical_gated5w", benchmark)][
                "every_gold_retained"
            ]
        )
        for benchmark in exact_benchmarks
    }
    scoped_rows = [
        row
        for row in rows
        if row["evaluation_split"] == selection_scope.split("-", 1)[0]
        and row["benchmark"] in exact_benchmarks
        and row["evaluable"]
    ]
    query_key_fields = ("benchmark", "split", "case_id", "query_id")
    baseline_by_query = {
        tuple(str(row[field]) for field in query_key_fields): bool(
            row["every_gold_retained"]
        )
        for row in scoped_rows
        if row["condition"] == "current_level15_lexical_gated5w"
    }
    condition_by_query = {
        (
            str(row["condition"]),
            *(str(row[field]) for field in query_key_fields),
        ): bool(row["every_gold_retained"])
        for row in scoped_rows
    }
    candidates = []
    for condition in conditions:
        if any((condition, benchmark) not in by_key for benchmark in exact_benchmarks):
            continue
        exact_rows = [by_key[(condition, benchmark)] for benchmark in exact_benchmarks]
        gaps = [
            float(row["every_gold_retained"]) - baseline[str(row["benchmark"])]
            for row in exact_rows
        ]
        lost_queries = 0
        gained_queries = 0
        for query_key, baseline_retained in baseline_by_query.items():
            retained = condition_by_query[(condition, *query_key)]
            lost_queries += int(baseline_retained and not retained)
            gained_queries += int(not baseline_retained and retained)
        candidates.append(
            {
                "condition": condition,
                "minimum_every_gold_gap_vs_current": min(gaps),
                "macro_every_gold_retained": statistics.fmean(
                    float(row["every_gold_retained"]) for row in exact_rows
                ),
                "macro_any_gold_retained": statistics.fmean(
                    float(row["any_gold_retained"]) for row in exact_rows
                ),
                "macro_candidate_fraction": statistics.fmean(
                    float(row["mean_candidate_fraction"]) for row in exact_rows
                ),
                "macro_candidate_notes": statistics.fmean(
                    float(row["mean_candidate_notes"]) for row in exact_rows
                ),
                "all_gold_queries_lost_vs_current": lost_queries,
                "all_gold_queries_gained_vs_current": gained_queries,
                "preserves_each_current_all_gold_query": lost_queries == 0,
                "meets_current_every_gold_on_each_exact_benchmark": (
                    min(gaps) >= 0 and lost_queries == 0
                ),
            }
        )
    feasible = [
        row
        for row in candidates
        if row["meets_current_every_gold_on_each_exact_benchmark"]
    ]
    pool = feasible or candidates
    selected = min(
        pool,
        key=lambda row: (
            -float(row["minimum_every_gold_gap_vs_current"])
            if not feasible
            else 0.0,
            float(row["macro_candidate_fraction"]),
            -float(row["macro_every_gold_retained"]),
            -float(row["macro_any_gold_retained"]),
            str(row["condition"]),
        ),
    )
    return {
        **selected,
        "baseline_every_gold_by_benchmark": baseline,
        "selection_scope": selection_scope,
        "selection_benchmarks": exact_benchmarks,
        "selection_rule": (
            "lose no development query whose every gold note is retained by "
            "the current filter, meet or exceed its every-gold rate on every "
            "exact-evidence benchmark, then minimize macro candidate fraction"
        ),
        "candidates": sorted(
            candidates,
            key=lambda row: (
                not row["meets_current_every_gold_on_each_exact_benchmark"],
                -float(row["minimum_every_gold_gap_vs_current"]),
                float(row["macro_candidate_fraction"]),
            ),
        ),
    }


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
    parser.add_argument("--skip-body-embeddings", action="store_true")
    parser.add_argument(
        "--focused-recovery",
        action="store_true",
        help="Evaluate the compact lexical/body recovery follow-up grid.",
    )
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
    cache_records: list[dict[str, Any]] = []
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
                    case_bodies = tuple(_unit_body(unit) for unit in loaded.units)
                    bodies_by_case[case.case_id] = case_bodies
                    if not args.skip_body_embeddings:
                        body_texts.update(case_bodies)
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
                ordered_queries = tuple(sorted(query_texts))
                query_matrix, _ = encoder.encode_queries(ordered_queries)
                query_embeddings = {
                    text: query_matrix[index]
                    for index, text in enumerate(ordered_queries)
                }
                cache_records.append(
                    {
                        "kind": "tag",
                        "path": str(cached.cache_path),
                        "hit": cached.cache_hit,
                        "bytes": cached.size_bytes,
                    }
                )
                body_cached = None
                if not args.skip_body_embeddings:
                    body_cached = encoder.encode_tag_texts(
                        body_texts,
                        namespace=f"{namespace}-note-bodies",
                    )
                    cache_records.append(
                        {
                            "kind": "note_body",
                            "path": str(body_cached.cache_path),
                            "hit": body_cached.cache_hit,
                            "bytes": body_cached.size_bytes,
                        }
                    )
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
                    if args.skip_body_embeddings:
                        body_matrix = None
                    else:
                        if body_cached is None:
                            raise RuntimeError("note-body embedding cache was not built")
                        body_matrix = np.stack(
                            [
                                body_cached.embeddings[body]
                                for body in bodies_by_case[prepared.case.case_id]
                            ]
                        ).astype(
                            np.float32, copy=False
                        )
                    for query in prepared.condition.queries_by_case.get(
                        prepared.case.case_id, ()
                    ):
                        evidence = _gold_evidence(
                            benchmark=benchmark,
                            query=query,
                            loaded=loaded,
                            adapter=prepared.condition.adapter,
                        )
                        query_embedding = query_embeddings[query.question]
                        lexical_ranked = rank_tag_matches(
                            query.question,
                            prepared.nodes,
                            config=LEXICAL_CONFIG,
                            limit=ALL_MATCHING_LIMIT,
                        )
                        body_overlaps = {
                            overlap: session_filter.filter(
                                query.question,
                                mode="lexical",
                                min_overlap=overlap,
                            )
                            for overlap in (1, 2, 3)
                        }
                        facets = facet_candidate_ids(
                            features, infer_query_facets(query.question)
                        )
                        idf_scores = idf_body_scores(query.question, features)
                        if body_matrix is None:
                            dense_body_scores = {unit_id: 0.0 for unit_id in unit_ids}
                        else:
                            values = body_matrix @ query_embedding
                            dense_body_scores = {
                                unit_id: float(values[index_value])
                                for index_value, unit_id in enumerate(unit_ids)
                            }
                        condition_sets = _condition_sets(
                            query=query.question,
                            index=index,
                            query_embedding=query_embedding,
                            lexical_ranked=lexical_ranked,
                            body_overlaps=body_overlaps,
                            facets=facets,
                            idf_scores=idf_scores,
                            dense_body_scores=dense_body_scores,
                            focused_recovery=args.focused_recovery,
                        )
                        evaluable = evidence.status == "evaluable"
                        common = {
                            "benchmark": benchmark,
                            "split": split,
                            "evaluation_split": _evaluation_split(
                                benchmark, split, prepared.case.case_id
                            ),
                            "case_id": prepared.case.case_id,
                            "query_id": query.query_id,
                            "question_type": query.question_type,
                            "question": query.question,
                            "annotation_status": evidence.status,
                            "gold_basis": evidence.basis,
                            "evaluable": evaluable,
                            "total_notes": len(loaded.units),
                            "gold_notes": len(evidence.candidate_units)
                            if evaluable
                            else None,
                            "gold_note_ids": _pipe(evidence.candidate_units),
                        }
                        for condition_name, candidate_ids in condition_sets.items():
                            row = {**common, "condition": condition_name}
                            row.update(
                                _candidate_metrics(
                                    candidate_ids,
                                    gold=evidence.candidate_units,
                                    evaluable=evaluable,
                                    total=len(loaded.units),
                                )
                            )
                            rows.append(row)
                    del body_matrix
                gc.collect()
                print(
                    f"[{benchmark}:{split}] completed cases "
                    f"{chunk_start + 1}-{min(chunk_start + len(chunk), len(cases))}",
                    flush=True,
                )
    summaries = _summarize(rows)
    selected = _select(summaries, rows)
    selected_condition = selected["condition"]
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    _write_csv(output / "per_query.csv", rows)
    _write_csv(output / "summary.csv", summaries)
    _write_csv(output / "development_selection.csv", selected["candidates"])
    selected_rows = [row for row in rows if row["condition"] == selected_condition]
    selected_summaries = [
        row for row in summaries if row["condition"] == selected_condition
    ]
    _write_csv(output / "selected_per_query.csv", selected_rows)
    _write_csv(output / "selected_summary.csv", selected_summaries)
    (output / "selected.json").write_text(
        json.dumps({key: value for key, value in selected.items() if key != "candidates"}, indent=2)
        + "\n",
        encoding="utf-8",
    )
    (output / "run.json").write_text(
        json.dumps(
            {
                "status": "smoke" if args.smoke else "complete",
                "experiment": "taggraph_filter_compactness_sweep_v1",
                "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
                "git_commit": _git_head(),
                "implementation_sha256": _sha256(Path(__file__).resolve()),
                "ingestion_model": args.ingestion_model,
                "benchmarks": benchmarks,
                "model": args.model,
                "model_revision": encoder.revision,
                "body_embeddings": not args.skip_body_embeddings,
                "focused_recovery": args.focused_recovery,
                "candidate_generation_uses_gold": False,
                "selection_objective": "every exact gold note first, compactness second",
                "selected_condition": selected_condition,
                "elapsed_seconds": time.perf_counter() - started,
                "tag_embedding_cache_records": cache_records,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
