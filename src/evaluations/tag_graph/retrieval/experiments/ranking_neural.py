"""Run Experiment 5N: neural ranking signals on frozen TagGraph candidates."""

from __future__ import annotations

import argparse
import gc
import importlib.metadata
import json
import platform
import statistics
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.evaluations.tag_graph.retrieval.experiments.baselines import (
    ATANT_SPLITS,
    BENCHMARKS,
    BenchmarkPaths,
    _catalog,
    _load_condition,
)
from src.evaluations.tag_graph.retrieval.experiments.query_normalization import (
    _git_head,
    _gold_units,
    _load_case_units,
    _manifest_identity,
    _sha256,
)
from src.evaluations.tag_graph.retrieval.experiments.ranking_features import (
    _combine_groups,
    _documents,
    _metrics,
    _split,
)
from src.evaluations.tag_graph.retrieval.experiments.tag_text_fusion import (
    _mean,
    _pipe,
    _write_csv,
)
from src.methods.tag_graph.retrieval.features import build_session_features
from src.methods.tag_graph.retrieval.filtering import (
    SessionFilter,
    expand_candidates_by_facet,
    facet_candidate_ids,
    fuse_candidate_channels,
    infer_query_facets,
)
from src.methods.tag_graph.retrieval.neural_ranking import (
    DEFAULT_CROSS_ENCODER_MODELS,
    DEFAULT_EMBEDDING_MODELS,
    DEFAULT_MODEL_CACHE,
    DEFAULT_NLI_MODEL,
    CrossEncoderRanker,
    EmbeddingSimilarityRanker,
    NliRanker,
    SpacyEntityRanker,
    TimedScores,
    fuse_scores,
    minmax_normalize,
)
from src.methods.tag_graph.retrieval.ranking_signals import (
    RankingSignalExtractor,
    normalize_signals,
    rank_candidates,
    weighted_scores,
)
from src.methods.tag_graph.retrieval.tag_candidates import build_tag_nodes, candidate_sessions
from src.methods.tag_graph.retrieval.tag_matching import TAG_MATCHING_CONFIGS, rank_tag_matches


ROOT = Path(__file__).resolve().parents[5]
DEFAULT_CORPUS_VERSION = "relation_hierarchy_v1"
DEFAULT_OUTPUT_DIR = (
    ROOT / "artifacts/evaluation_results/relation_hierarchy_v1/experiments/ranking_neural"
)
DEFAULT_WEIGHTS = (0.0, 0.25, 0.50, 0.75, 1.0)
DETERMINISTIC_WEIGHTS = _combine_groups(.25, .25, 0.0, .50, 0.0)
MODEL_SPECS = {
    "minilm_embedding": ("embedding", DEFAULT_EMBEDDING_MODELS[0]),
    "bge_small_embedding": ("embedding", DEFAULT_EMBEDDING_MODELS[1]),
    "tinybert_cross_encoder": ("cross_encoder", DEFAULT_CROSS_ENCODER_MODELS[0]),
    "minilm_cross_encoder": ("cross_encoder", DEFAULT_CROSS_ENCODER_MODELS[1]),
    "spacy_entity": ("entity", "en_core_web_sm"),
    "minilm_nli": ("nli", DEFAULT_NLI_MODEL),
}


def _runtime_versions() -> dict[str, str]:
    packages = (
        "sentence-transformers", "transformers", "torch", "spacy",
        "en-core-web-sm", "numpy",
    )
    return {
        package: importlib.metadata.version(package)
        for package in packages
    }


def _percentile(values: Sequence[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = fraction * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    blend = position - lower
    return ordered[lower] * (1 - blend) + ordered[upper] * blend


def _build_ranker(
    alias: str,
    *,
    device: str,
    cache_dir: Path,
    local_files_only: bool,
) -> Any:
    family, model_name = MODEL_SPECS[alias]
    if family == "embedding":
        return EmbeddingSimilarityRanker(
            model_name,
            device=device,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
            query_prefix=(
                "Represent this sentence for searching relevant passages: "
                if alias == "bge_small_embedding" else ""
            ),
        )
    if family == "cross_encoder":
        return CrossEncoderRanker(
            model_name,
            device=device,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
    if family == "entity":
        return SpacyEntityRanker(model_name)
    if family == "nli":
        return NliRanker(
            model_name,
            device=device,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
    raise ValueError(f"unknown model family: {family}")


def _neural_scores(ranker: Any, query: str, candidates: Sequence[str]) -> TimedScores:
    if not candidates:
        return TimedScores({}, 0.0, 0)
    return ranker.score(query, candidates)


def run_benchmark(
    *,
    alias: str,
    ranker: Any,
    benchmark: str,
    split: str | None,
    paths: BenchmarkPaths,
    neural_weights: Sequence[float],
    case_limit: int | None,
    query_limit: int | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], Any]:
    loaded_condition = _load_condition(
        benchmark=benchmark,
        split=split,
        paths=paths,
        case_limit=case_limit,
        query_limit=query_limit,
    )
    rows: list[dict[str, Any]] = []
    runtime_rows: list[dict[str, Any]] = []
    family, model_name = MODEL_SPECS[alias]
    for case in loaded_condition.cases:
        loaded = _load_case_units(condition=loaded_condition, case=case)
        documents = _documents(case, loaded)
        index_seconds = ranker.index(documents)
        runtime_rows.append({
            "model": alias,
            "model_name": model_name,
            "family": family,
            "benchmark": benchmark,
            "benchmark_split": split or "all",
            "case_id": case.case_id,
            "indexed_units": len(documents),
            "offline_index_seconds": index_seconds,
        })
        features = build_session_features(loaded.units)
        nodes = build_tag_nodes(features)
        body_filter = SessionFilter(features, normalization="morphological")
        deterministic_extractor = RankingSignalExtractor(documents)
        for query in loaded_condition.queries_by_case.get(case.case_id, ()):
            gold, status, details = _gold_units(
                benchmark=benchmark,
                query=query,
                loaded=loaded,
                adapter=loaded_condition.adapter,
            )
            ranked_tags = rank_tag_matches(
                query.question,
                nodes,
                config=TAG_MATCHING_CONFIGS["wordnet_specificity"],
                limit=max(1, len(nodes)),
            )
            tag_ids = candidate_sessions(ranked_tags)
            body_ids = body_filter.filter(query.question, mode="lexical", min_overlap=1)
            fused = fuse_candidate_channels(tag_ids, body_ids, strategy="two_tier")
            fused = expand_candidates_by_facet(
                fused,
                facet_candidate_ids(features, infer_query_facets(query.question)),
                max_base_candidates=0,
            )
            candidate_ids = tuple(sorted(fused.candidate_ids))
            raw = deterministic_extractor.score_query(query.question, fused.provenance)
            deterministic_all = weighted_scores(normalize_signals(raw), DETERMINISTIC_WEIGHTS)
            deterministic = minmax_normalize({
                unit_id: deterministic_all[unit_id] for unit_id in candidate_ids
            })
            timed = _neural_scores(ranker, query.question, candidate_ids)
            neural = minmax_normalize(timed.scores)
            evaluable = status == "evaluable"
            for neural_weight in neural_weights:
                scores = fuse_scores(
                    deterministic,
                    neural,
                    neural_weight=neural_weight,
                )
                ranked = rank_candidates(scores, candidate_ids)
                metric = _metrics(ranked, gold) if evaluable else {
                    "first_gold_rank": None,
                    "mrr_at_5": None,
                    "hit_at_1": None,
                    "hit_at_3": None,
                    "hit_at_5": None,
                    "recall_at_5": None,
                    "all_gold_at_5": None,
                }
                rows.append({
                    "benchmark": benchmark,
                    "benchmark_split": split or "all",
                    "evaluation_split": _split(
                        benchmark, split or "all", case.case_id, query.query_id
                    ),
                    "model": alias,
                    "model_name": model_name,
                    "family": family,
                    "neural_weight": neural_weight,
                    "case_id": case.case_id,
                    "query_id": query.query_id,
                    "question_type": query.question_type,
                    "question": query.question,
                    "annotation_status": status,
                    "annotation_details": _pipe(details),
                    "evaluable": evaluable,
                    "candidate_units": len(candidate_ids),
                    "candidate_any_gold": bool(set(candidate_ids) & gold) if evaluable else None,
                    "candidate_all_gold": gold <= set(candidate_ids) if evaluable else None,
                    "gold_units": len(gold) if evaluable else None,
                    "gold_unit_ids": _pipe(gold),
                    "top_5_ordered": "|".join(ranked[:5]),
                    **metric,
                    # Weight zero represents deploying the deterministic baseline,
                    # where the neural model would not be invoked.
                    "incremental_seconds": (
                        timed.elapsed_seconds if neural_weight > 0 else 0.0
                    ),
                    "measured_model_seconds": timed.elapsed_seconds,
                    "pairs_scored": timed.pairs_scored if neural_weight > 0 else 0,
                })
    return rows, runtime_rows, loaded_condition


def summarize(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, float, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        key = (str(row["benchmark"]), str(row["model"]), float(row["neural_weight"]))
        groups[(*key, str(row["evaluation_split"]))].append(row)
        groups[(*key, "all")].append(row)
    output = []
    for (benchmark, model, weight, evaluation_split), group in sorted(groups.items()):
        evaluable = [row for row in group if row["evaluable"]]
        latencies = [float(row["incremental_seconds"]) for row in group]
        measured = [float(row["measured_model_seconds"]) for row in group]
        pairs = [int(row["pairs_scored"]) for row in group]
        output.append({
            "benchmark": benchmark,
            "model": model,
            "model_name": group[0]["model_name"],
            "family": group[0]["family"],
            "neural_weight": weight,
            "evaluation_split": evaluation_split,
            "queries": len(group),
            "evaluable_queries": len(evaluable),
            "mrr_at_5": _mean(row["mrr_at_5"] for row in evaluable),
            "hit_at_1": _mean(row["hit_at_1"] for row in evaluable),
            "hit_at_5": _mean(row["hit_at_5"] for row in evaluable),
            "recall_at_5": _mean(row["recall_at_5"] for row in evaluable),
            "all_gold_at_5": _mean(row["all_gold_at_5"] for row in evaluable),
            "mean_candidates": _mean(row["candidate_units"] for row in group),
            "mean_incremental_ms": statistics.fmean(latencies) * 1000 if latencies else None,
            "median_incremental_ms": statistics.median(latencies) * 1000 if latencies else None,
            "p95_incremental_ms": _percentile(latencies, .95) * 1000 if latencies else None,
            "mean_measured_model_ms": statistics.fmean(measured) * 1000 if measured else None,
            "median_measured_model_ms": statistics.median(measured) * 1000 if measured else None,
            "p95_measured_model_ms": _percentile(measured, .95) * 1000 if measured else None,
            "mean_pairs_scored": statistics.fmean(pairs) if pairs else None,
        })
    return output


def select_weights(summaries: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    by_model: dict[str, dict[float, list[Mapping[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in summaries:
        if row["evaluation_split"] == "development":
            by_model[str(row["model"])][float(row["neural_weight"])].append(row)
    selected = []
    for model, weight_groups in sorted(by_model.items()):
        candidates = []
        for weight, group in sorted(weight_groups.items()):
            candidates.append({
                "model": model,
                "neural_weight": weight,
                "benchmarks": len(group),
                "macro_mrr_at_5": _mean(row["mrr_at_5"] for row in group),
                "macro_recall_at_5": _mean(row["recall_at_5"] for row in group),
                "macro_hit_at_1": _mean(row["hit_at_1"] for row in group),
                "mean_incremental_ms": _mean(row["mean_incremental_ms"] for row in group),
            })
        winner = max(candidates, key=lambda row: (
            row["macro_mrr_at_5"],
            row["macro_recall_at_5"],
            row["macro_hit_at_1"],
            -row["mean_incremental_ms"],
            -row["neural_weight"],
        ))
        selected.append(winner)
    return selected


def _write_summary(
    path: Path,
    summaries: Sequence[Mapping[str, Any]],
    selected: Sequence[Mapping[str, Any]],
) -> None:
    selected_weights = {
        str(row["model"]): float(row["neural_weight"]) for row in selected
    }
    heldout = [
        row for row in summaries
        if row["evaluation_split"] == "evaluation"
        and float(row["neural_weight"]) == selected_weights.get(str(row["model"]))
    ]
    columns = (
        "benchmark", "model", "neural_weight", "mrr_at_5", "hit_at_1",
        "hit_at_5", "recall_at_5", "mean_incremental_ms",
        "mean_measured_model_ms", "p95_measured_model_ms",
    )
    lines = [
        "# Neural ranking signals",
        "",
        "Weights were selected independently for each model on the development split.",
        "Latency is warm model time on CPU; model loading and document indexing are excluded.",
        "Incremental time is zero when development selected a zero neural weight; measured model time shows what invoking that rejected model cost.",
        "",
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in heldout:
        values = [
            f"{row[column]:.4f}" if isinstance(row[column], float) else str(row[column])
            for column in columns
        ]
        lines.append("| " + " | ".join(values) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", action="append", choices=BENCHMARKS)
    parser.add_argument("--model", action="append", choices=tuple(MODEL_SPECS))
    parser.add_argument("--neural-weight", action="append", type=float)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--model-cache", type=Path, default=DEFAULT_MODEL_CACHE)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--corpus-version", default=DEFAULT_CORPUS_VERSION)
    parser.add_argument("--corpus-root", type=Path)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--query-limit", type=int)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    aliases = tuple(args.model or MODEL_SPECS)
    neural_weights = tuple(args.neural_weight or DEFAULT_WEIGHTS)
    if any(not 0 <= weight <= 1 for weight in neural_weights):
        raise SystemExit("--neural-weight values must be between zero and one")
    benchmarks = tuple(args.benchmark or BENCHMARKS)
    case_limit = 1 if args.smoke else args.limit
    query_limit = 5 if args.smoke else args.query_limit
    catalog = _catalog(args.corpus_version, args.corpus_root)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict[str, Any]] = []
    runtime_rows: list[dict[str, Any]] = []
    identities: dict[str, Any] = {}
    model_metadata: list[dict[str, Any]] = []

    for alias in aliases:
        print(f"loading {alias}", flush=True)
        ranker = _build_ranker(
            alias,
            device=args.device,
            cache_dir=args.model_cache,
            local_files_only=args.offline,
        )
        metadata = {
            "model": alias,
            "model_name": ranker.model_name,
            "family": ranker.family,
            "device": ranker.device,
            "parameter_count": ranker.parameter_count,
            "estimated_fp32_megabytes": (
                ranker.parameter_count * 4 / 1_000_000
                if ranker.parameter_count is not None else None
            ),
            "load_seconds": ranker.load_seconds,
            "query_prefix": getattr(ranker, "query_prefix", ""),
        }
        model_metadata.append(metadata)
        for benchmark in benchmarks:
            splits: tuple[str | None, ...] = (
                ATANT_SPLITS if benchmark == "atant" else (None,)
            )
            case_dirs: list[Path] = []
            for split in splits:
                rows, runtimes, loaded = run_benchmark(
                    alias=alias,
                    ranker=ranker,
                    benchmark=benchmark,
                    split=split,
                    paths=catalog[benchmark],
                    neural_weights=neural_weights,
                    case_limit=case_limit,
                    query_limit=query_limit,
                )
                all_rows.extend(rows)
                runtime_rows.extend(runtimes)
                case_dirs.extend(loaded.case_dirs.values())
                print(
                    f"completed {alias} {benchmark}:{split or 'all'} "
                    f"queries={len(rows) // len(neural_weights)}",
                    flush=True,
                )
            identities[benchmark] = _manifest_identity(case_dirs)
        # Save recoverable partial results before freeing a large model.
        _write_csv(output / "per_query.csv", all_rows)
        _write_csv(output / "offline_indexing.csv", runtime_rows)
        _write_csv(output / "models.csv", model_metadata)
        del ranker
        gc.collect()

    summaries = summarize(all_rows)
    selected = select_weights(summaries)
    _write_csv(output / "summary.csv", summaries)
    _write_csv(output / "selected_weights.csv", selected)
    _write_summary(output / "summary.md", summaries, selected)
    manifest = {
        "status": "smoke" if args.smoke else "complete",
        "experiment": "taggraph_ranking_neural_v1",
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_head(),
        "implementation_sha256": _sha256(Path(__file__).resolve()),
        "dependency_sha256": {
            "neural_ranking.py": _sha256(
                ROOT / "src/methods/tag_graph/retrieval/neural_ranking.py"
            ),
        },
        "corpus_version": args.corpus_version,
        "benchmarks": benchmarks,
        "models": model_metadata,
        "model_cache": str(args.model_cache.expanduser().resolve()),
        "device": args.device,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "runtime_versions": _runtime_versions(),
        "neural_weights": neural_weights,
        "base_filter": "experiment_3_two_tier_body_o1_facet_if_empty",
        "deterministic_base_weights": DETERMINISTIC_WEIGHTS,
        "development_fraction": .30,
        "split_seed": "taggraph-ranking-v1",
        "selection_rule": (
            "per model: maximum macro development MRR@5, then recall@5, "
            "hit@1, lower latency, and lower neural weight"
        ),
        "selected_weights": selected,
        "case_limit": case_limit,
        "query_limit": query_limit,
        "rows": len(all_rows),
        "datasets": {
            benchmark: {
                "path": str(catalog[benchmark].dataset),
                "sha256": _sha256(catalog[benchmark].dataset),
                "corpus": str(catalog[benchmark].corpus),
                "identity": identities[benchmark],
            }
            for benchmark in benchmarks
        },
    }
    (output / "run.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {output}", flush=True)


if __name__ == "__main__":
    main()
