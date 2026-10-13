"""Run Experiment 6: compare complete rankers on fixed and native candidates."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.evaluations.tag_graph.retrieval.experiments.baselines import (
    ATANT_SPLITS,
    BENCHMARKS,
    BenchmarkPaths,
    FixedDate,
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
    _documents,
    _metrics,
    _random_scores,
    _split,
)
from src.evaluations.tag_graph.retrieval.experiments.tag_text_fusion import (
    _mean,
    _pipe,
    _write_csv,
)
from src.methods.tag_graph.graph import TagGraph
from src.methods.tag_graph.retrieval.features import build_session_features
from src.methods.tag_graph.retrieval.filtering import (
    SessionFilter,
    expand_candidates_by_facet,
    facet_candidate_ids,
    fuse_candidate_channels,
    infer_query_facets,
)
from src.methods.tag_graph.retrieval.method_ranking import (
    aggregate_file_scores,
    positive_candidates,
    rank_score_map,
    reciprocal_rank_fusion,
    weighted_score_fusion,
)
from src.methods.tag_graph.retrieval.ranking_signals import (
    RankingSignalExtractor,
    normalize_signals,
    weighted_scores,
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
DEFAULT_CORPUS_VERSION = "relation_hierarchy_v1"
DEFAULT_OUTPUT_DIR = (
    ROOT
    / "artifacts/evaluation_results/relation_hierarchy_v1/experiments/ranking_methods"
)

EXPERIMENT5_SELECTED_WEIGHTS = {
    "body_idf": .10,
    "bm25": .0875,
    "exact_rare_term": .0375,
    "phrase_match": .0125,
    "focus": .0125,
    "tag_idf": .1625,
    "tag_specificity": .0625,
    "facet_match": .025,
    "entity_match": .125,
    "date_match": .125,
    "concept_proximity": .125,
    "status_match": .0625,
    "supersession": .0625,
}
EXPERIMENT5_PREVIOUS_WEIGHTS = {
    "body_idf": .1875,
    "bm25": .15,
    "tag_idf": .225,
    "tag_specificity": .075,
    "exact_rare_term": .075,
    "channel_agreement": .0375,
    "source_priority": .25,
}


@dataclass(frozen=True)
class GraphMethod:
    name: str
    family: str
    strategy: str = "localized"
    mode: str = "baseline"
    use_tfidf: bool = False
    rel_weights: Mapping[str, float] | None = None


GRAPH_METHODS = (
    GraphMethod("localized_baseline", "localized"),
    GraphMethod(
        "localized_direct_only",
        "localized_relation_ablation",
        rel_weights={
            "direct": 1.0,
            "descendant": 0.0,
            "ancestor": 0.0,
            "sibling": 0.0,
        },
    ),
    GraphMethod(
        "localized_direct_ancestor",
        "localized_relation_ablation",
        rel_weights={
            "direct": 1.0,
            "descendant": 0.0,
            "ancestor": 0.2,
            "sibling": 0.0,
        },
    ),
    GraphMethod(
        "localized_direct_descendant",
        "localized_relation_ablation",
        rel_weights={
            "direct": 1.0,
            "descendant": 0.5,
            "ancestor": 0.0,
            "sibling": 0.0,
        },
    ),
    GraphMethod("localized_tfidf", "localized", use_tfidf=True),
    GraphMethod("localized_no_recency", "localized_ablation", mode="no_recency"),
    GraphMethod("localized_no_siblings", "localized_ablation", mode="no_siblings"),
    GraphMethod("localized_token_idf", "localized_ablation", mode="token_idf_match"),
    GraphMethod("localized_complete_tag_idf", "localized_ablation", mode="complete_tag_idf"),
    GraphMethod("localized_max_per_branch", "localized_ablation", mode="max_per_branch"),
    GraphMethod("localized_full_specificity", "localized_ablation", mode="full_specificity"),
    GraphMethod("adaptive_diffusion", "adaptive_random_walk", strategy="adaptive"),
)


def fixed_method_names() -> tuple[str, ...]:
    base = (
        "random",
        "bm25",
        "experiment5_previous",
        "experiment5_selected",
        *(method.name for method in GRAPH_METHODS),
    )
    fusion = tuple(
        f"experiment5_plus_{method}_{weight}"
        for method in (
            "localized_tfidf",
            "localized_full_specificity",
            "adaptive_diffusion",
        )
        for weight in (25, 50)
    )
    return (*base, *fusion, "rrf_selected_full_specificity", "rrf_selected_adaptive")


def _method_family(name: str) -> str:
    if name == "random":
        return "control"
    if name in {"bm25", "experiment5_previous", "experiment5_selected"}:
        return "interpretable_baseline"
    if name.startswith("experiment5_plus_"):
        return "normalized_score_fusion"
    if name.startswith("rrf_"):
        return "reciprocal_rank_fusion"
    return next(method.family for method in GRAPH_METHODS if method.name == name)


def _fixed_candidates(question: str, features: Sequence[Any]) -> Any:
    nodes = build_tag_nodes(features)
    ranked_tags = rank_tag_matches(
        question,
        nodes,
        config=TAG_MATCHING_CONFIGS["wordnet_specificity"],
        limit=max(1, len(nodes)),
    )
    tag_ids = candidate_sessions(ranked_tags)
    body_ids = SessionFilter(
        features, normalization="morphological"
    ).filter(question, mode="lexical", min_overlap=1)
    fused = fuse_candidate_channels(tag_ids, body_ids, strategy="two_tier")
    return expand_candidates_by_facet(
        fused,
        facet_candidate_ids(features, infer_query_facets(question)),
        max_base_candidates=0,
    )


def _graph_score_map(
    *,
    graph: TagGraph,
    query: str,
    method: GraphMethod,
    unit_files: Mapping[str, Sequence[Path]],
    file_count: int,
) -> tuple[dict[str, float], dict[str, Any]]:
    if method.strategy == "adaptive":
        trace = graph.engine.trace_search(
            query,
            k=max(1, file_count),
            strategy="adaptive",
        )
        file_scores = dict(trace.ranked_file_scores)
        diagnostics = {
            "found_tags": len(trace.found_tags),
            "tag_seeds": len(trace.tag_seeds),
            "file_seeds": len(trace.file_seeds),
            "fallback_uniform_restart": trace.fallback_uniform_restart,
        }
    else:
        localized_options: dict[str, Any] = {"mode": method.mode}
        if method.rel_weights is not None:
            localized_options["rel_weights"] = dict(method.rel_weights)
        hits = graph.engine.search(
            query,
            k=max(1, file_count),
            use_tfidf=method.use_tfidf,
            strategy="localized",
            **localized_options,
        )
        file_scores = {str(hit.path): hit.score for hit in hits}
        diagnostics = {
            "found_tags": None,
            "tag_seeds": None,
            "file_seeds": None,
            "fallback_uniform_restart": None,
        }
    return aggregate_file_scores(file_scores, unit_files), diagnostics


def _all_fixed_scores(
    *,
    query_key: str,
    normalized_signals: Mapping[str, Mapping[str, float]],
    graph_scores: Mapping[str, Mapping[str, float]],
) -> dict[str, dict[str, float]]:
    unit_ids = tuple(normalized_signals)
    selected = weighted_scores(normalized_signals, EXPERIMENT5_SELECTED_WEIGHTS)
    scores: dict[str, dict[str, float]] = {
        "random": _random_scores(query_key, unit_ids),
        "bm25": {
            unit_id: normalized_signals[unit_id]["bm25"] for unit_id in unit_ids
        },
        "experiment5_previous": weighted_scores(
            normalized_signals, EXPERIMENT5_PREVIOUS_WEIGHTS
        ),
        "experiment5_selected": selected,
        **{name: dict(values) for name, values in graph_scores.items()},
    }
    for graph_name in (
        "localized_tfidf",
        "localized_full_specificity",
        "adaptive_diffusion",
    ):
        for percent in (25, 50):
            scores[f"experiment5_plus_{graph_name}_{percent}"] = weighted_score_fusion(
                selected,
                scores[graph_name],
                secondary_weight=percent / 100,
            )
    scores["rrf_selected_full_specificity"] = reciprocal_rank_fusion(
        (selected, scores["localized_full_specificity"])
    )
    scores["rrf_selected_adaptive"] = reciprocal_rank_fusion(
        (selected, scores["adaptive_diffusion"])
    )
    return scores


def run_benchmark(
    *,
    benchmark: str,
    split: str | None,
    paths: BenchmarkPaths,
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
    diagnostics: list[dict[str, Any]] = []
    for case in loaded_condition.cases:
        loaded = _load_case_units(condition=loaded_condition, case=case)
        features = build_session_features(loaded.units)
        extractor = RankingSignalExtractor(_documents(case, loaded))
        graph = TagGraph(storage_dir=loaded_condition.case_dirs[case.case_id], llm=None)
        graph._refresh_engine()
        unit_files = {
            unit.unit_id: tuple(note.path for note in unit.notes)
            for unit in loaded.units
        }
        file_count = sum(len(paths) for paths in unit_files.values())

        import src.methods.tag_graph.retrieval as retrieval_package

        if case.interactions:
            FixedDate.current = max(
                interaction.note_date for interaction in case.interactions
            )
            retrieval_package.date = FixedDate

        for query in loaded_condition.queries_by_case.get(case.case_id, ()):
            gold, status, details = _gold_units(
                benchmark=benchmark,
                query=query,
                loaded=loaded,
                adapter=loaded_condition.adapter,
            )
            evaluable = status == "evaluable"
            filter_started = time.perf_counter()
            fused = _fixed_candidates(query.question, features)
            filter_seconds = time.perf_counter() - filter_started
            feature_started = time.perf_counter()
            raw_signals = extractor.score_query(query.question, fused.provenance)
            normalized_signals = normalize_signals(raw_signals)
            feature_seconds = time.perf_counter() - feature_started
            graph_score_maps = {}
            method_seconds = {}
            for method in GRAPH_METHODS:
                method_started = time.perf_counter()
                score_map, method_diagnostics = _graph_score_map(
                    graph=graph,
                    query=query.question,
                    method=method,
                    unit_files=unit_files,
                    file_count=file_count,
                )
                graph_score_maps[method.name] = score_map
                method_seconds[method.name] = time.perf_counter() - method_started
                diagnostics.append({
                    "benchmark": benchmark,
                    "benchmark_split": split or "all",
                    "case_id": case.case_id,
                    "query_id": query.query_id,
                    "method": method.name,
                    "native_positive_units": len(positive_candidates(score_map)),
                    "maximum_unit_score": max(score_map.values(), default=0.0),
                    **method_diagnostics,
                })
            query_key = f"{benchmark}:{split or 'all'}:{case.case_id}:{query.query_id}"
            fixed_scores = _all_fixed_scores(
                query_key=query_key,
                normalized_signals=normalized_signals,
                graph_scores=graph_score_maps,
            )
            common = {
                "benchmark": benchmark,
                "benchmark_split": split or "all",
                "evaluation_split": _split(
                    benchmark, split or "all", case.case_id, query.query_id
                ),
                "case_id": case.case_id,
                "query_id": query.query_id,
                "question_type": query.question_type,
                "question": query.question,
                "annotation_status": status,
                "annotation_details": _pipe(details),
                "evaluable": evaluable,
                "candidate_unit": "note" if benchmark == "atant" else "session",
                "total_units": len(loaded.units),
                "gold_units": len(gold) if evaluable else None,
                "gold_unit_ids": _pipe(gold),
            }
            ranking_seconds = {
                "random": 0.0,
                "bm25": feature_seconds,
                "experiment5_previous": feature_seconds,
                "experiment5_selected": feature_seconds,
                **method_seconds,
                "experiment5_plus_localized_tfidf_25": (
                    feature_seconds + method_seconds["localized_tfidf"]
                ),
                "experiment5_plus_localized_tfidf_50": (
                    feature_seconds + method_seconds["localized_tfidf"]
                ),
                "experiment5_plus_localized_full_specificity_25": (
                    feature_seconds + method_seconds["localized_full_specificity"]
                ),
                "experiment5_plus_localized_full_specificity_50": (
                    feature_seconds + method_seconds["localized_full_specificity"]
                ),
                "experiment5_plus_adaptive_diffusion_25": (
                    feature_seconds + method_seconds["adaptive_diffusion"]
                ),
                "experiment5_plus_adaptive_diffusion_50": (
                    feature_seconds + method_seconds["adaptive_diffusion"]
                ),
                "rrf_selected_full_specificity": (
                    feature_seconds + method_seconds["localized_full_specificity"]
                ),
                "rrf_selected_adaptive": (
                    feature_seconds + method_seconds["adaptive_diffusion"]
                ),
            }
            for method_name in fixed_method_names():
                ranked = rank_score_map(fixed_scores[method_name], fused.candidate_ids)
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
                    **common,
                    "scope": "fixed_candidates",
                    "method": method_name,
                    "family": _method_family(method_name),
                    "selectable": method_name != "random",
                    "candidate_units": len(fused.candidate_ids),
                    "candidate_any_gold": bool(fused.candidate_ids & gold) if evaluable else None,
                    "candidate_all_gold": gold <= fused.candidate_ids if evaluable else None,
                    "top_5_ordered": "|".join(ranked[:5]),
                    **metric,
                    "filter_seconds": filter_seconds,
                    "elapsed_seconds": ranking_seconds[method_name],
                })
            for method in GRAPH_METHODS:
                native_candidates = positive_candidates(graph_score_maps[method.name])
                ranked = rank_score_map(graph_score_maps[method.name], native_candidates)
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
                    **common,
                    "scope": "native_end_to_end",
                    "method": method.name,
                    "family": method.family,
                    "selectable": False,
                    "candidate_units": len(native_candidates),
                    "candidate_any_gold": bool(native_candidates & gold) if evaluable else None,
                    "candidate_all_gold": gold <= native_candidates if evaluable else None,
                    "top_5_ordered": "|".join(ranked[:5]),
                    **metric,
                    "filter_seconds": None,
                    "elapsed_seconds": method_seconds[method.name],
                })
    return rows, diagnostics, loaded_condition


def summarize(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        key = (
            str(row["benchmark"]),
            str(row["scope"]),
            str(row["method"]),
            str(row["evaluation_split"]),
        )
        groups[key].append(row)
        groups[(key[0], key[1], key[2], "all")].append(row)
    output = []
    for (benchmark, scope, method, evaluation_split), group in sorted(groups.items()):
        evaluable = [row for row in group if row["evaluable"]]
        output.append({
            "benchmark": benchmark,
            "scope": scope,
            "method": method,
            "family": group[0]["family"],
            "evaluation_split": evaluation_split,
            "queries": len(group),
            "evaluable_queries": len(evaluable),
            "mrr_at_5": _mean(row["mrr_at_5"] for row in evaluable),
            "hit_at_1": _mean(row["hit_at_1"] for row in evaluable),
            "hit_at_3": _mean(row["hit_at_3"] for row in evaluable),
            "hit_at_5": _mean(row["hit_at_5"] for row in evaluable),
            "recall_at_5": _mean(row["recall_at_5"] for row in evaluable),
            "all_gold_at_5": _mean(row["all_gold_at_5"] for row in evaluable),
            "candidate_any_gold": _mean(row["candidate_any_gold"] for row in evaluable),
            "candidate_all_gold": _mean(row["candidate_all_gold"] for row in evaluable),
            "mean_candidates": _mean(row["candidate_units"] for row in evaluable),
            "mean_query_seconds": _mean(row["elapsed_seconds"] for row in evaluable),
        })
    return output


def select_fixed_method(
    summaries: Sequence[Mapping[str, Any]],
) -> tuple[str, list[dict[str, Any]]]:
    dev = [
        row
        for row in summaries
        if row["scope"] == "fixed_candidates"
        and row["evaluation_split"] == "development"
        and row["method"] != "random"
    ]
    if not dev:
        dev = [
            row
            for row in summaries
            if row["scope"] == "fixed_candidates"
            and row["evaluation_split"] == "all"
            and row["method"] != "random"
        ]
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in dev:
        grouped[str(row["method"])].append(row)
    macro = [
        {
            "method": method,
            "benchmarks": len(group),
            "macro_mrr_at_5": _mean(row["mrr_at_5"] for row in group),
            "macro_recall_at_5": _mean(row["recall_at_5"] for row in group),
            "macro_hit_at_1": _mean(row["hit_at_1"] for row in group),
        }
        for method, group in sorted(grouped.items())
    ]
    selected = max(
        macro,
        key=lambda row: (
            row["macro_mrr_at_5"],
            row["macro_recall_at_5"],
            row["macro_hit_at_1"],
            row["method"],
        ),
    )["method"]
    return str(selected), macro


def _write_summary_markdown(
    path: Path, summaries: Sequence[Mapping[str, Any]], selected: str
) -> None:
    rows = [
        row
        for row in summaries
        if row["evaluation_split"] == "evaluation"
        and (
            row["scope"] == "native_end_to_end"
            or row["method"] in {
                "bm25",
                "experiment5_selected",
                "localized_tfidf",
                "localized_full_specificity",
                "adaptive_diffusion",
                selected,
            }
        )
    ]
    lines = [
        "# Alternative ranking methods",
        "",
        f"Development-selected fixed-candidate method: `{selected}`.",
        "",
        "| benchmark | scope | method | MRR@5 | Hit@1 | Hit@5 | Recall@5 | mean candidates |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            "| {benchmark} | {scope} | {method} | {mrr_at_5:.4f} | "
            "{hit_at_1:.4f} | {hit_at_5:.4f} | {recall_at_5:.4f} | "
            "{mean_candidates:.3f} |".format(**row)
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", action="append", choices=BENCHMARKS)
    parser.add_argument("--corpus-version", default=DEFAULT_CORPUS_VERSION)
    parser.add_argument("--corpus-root", type=Path)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--query-limit", type=int)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    benchmarks = tuple(args.benchmark or BENCHMARKS)
    case_limit = 1 if args.smoke else args.limit
    query_limit = 5 if args.smoke else args.query_limit
    catalog = _catalog(args.corpus_version, args.corpus_root)
    rows: list[dict[str, Any]] = []
    diagnostics: list[dict[str, Any]] = []
    identities: dict[str, Any] = {}
    for benchmark in benchmarks:
        splits: tuple[str | None, ...] = (
            ATANT_SPLITS if benchmark == "atant" else (None,)
        )
        case_dirs: list[Path] = []
        for split in splits:
            condition_rows, condition_diagnostics, loaded = run_benchmark(
                benchmark=benchmark,
                split=split,
                paths=catalog[benchmark],
                case_limit=case_limit,
                query_limit=query_limit,
            )
            rows.extend(condition_rows)
            diagnostics.extend(condition_diagnostics)
            case_dirs.extend(loaded.case_dirs.values())
            query_count = len({
                (row["case_id"], row["query_id"])
                for row in condition_rows
            })
            print(
                f"completed {benchmark}:{split or 'all'} queries={query_count}",
                flush=True,
            )
        identities[benchmark] = _manifest_identity(case_dirs)

    summaries = summarize(rows)
    selected, macro = select_fixed_method(summaries)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    _write_csv(output / "summary.csv", summaries)
    _write_csv(output / "development_macro.csv", macro)
    _write_csv(output / "per_query.csv", rows)
    _write_csv(output / "diagnostics.csv", diagnostics)
    _write_summary_markdown(output / "summary.md", summaries, selected)
    conditions = [
        {
            "scope": "fixed_candidates",
            "method": name,
            "family": _method_family(name),
            "selectable": name != "random",
        }
        for name in fixed_method_names()
    ] + [
        {
            "scope": "native_end_to_end",
            "method": method.name,
            "family": method.family,
            "selectable": False,
        }
        for method in GRAPH_METHODS
    ]
    _write_csv(output / "conditions.csv", conditions)
    manifest = {
        "status": "smoke" if args.smoke else "complete",
        "experiment": "taggraph_ranking_methods_v1",
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_head(),
        "implementation_sha256": _sha256(Path(__file__).resolve()),
        "dependency_sha256": {
            "ranking_signals.py": _sha256(
                ROOT / "src/methods/tag_graph/retrieval/ranking_signals.py"
            ),
            "method_ranking.py": _sha256(
                ROOT / "src/methods/tag_graph/retrieval/method_ranking.py"
            ),
            "adaptive.py": _sha256(
                ROOT / "src/methods/tag_graph/retrieval/strategies/adaptive.py"
            ),
            "localized.py": _sha256(
                ROOT / "src/methods/tag_graph/retrieval/strategies/localized.py"
            ),
        },
        "corpus_version": args.corpus_version,
        "benchmarks": benchmarks,
        "base_filter": "experiment_3_two_tier_body_o1_facet_if_empty",
        "fixed_candidate_aggregation": "maximum note score per session",
        "development_fraction": .30,
        "split_seed": "taggraph-ranking-v1",
        "selection_rule": "maximum macro development MRR@5, then recall@5, then hit@1",
        "selected_fixed_method": selected,
        "adaptive_aliases": ["AdaptiveGraphRetriever", "taggraph_diffusion"],
        "adaptive_alias_note": "Both aliases call the same adaptive random-walk strategy and are evaluated once.",
        "model_based_methods": {
            "status": "not_run",
            "reason": "No pinned embedding or cross-encoder model and runtime are present in the project environment.",
        },
        "conditions": conditions,
        "case_limit": case_limit,
        "query_limit": query_limit,
        "rows": len(rows),
        "datasets": {
            benchmark: {
                "path": str(catalog[benchmark].dataset),
                "sha256": _sha256(catalog[benchmark].dataset),
                "corpus": str(catalog[benchmark].corpus),
                "identity": identities[benchmark],
            }
            for benchmark in benchmarks
        },
        "development_macro": macro,
        "selected_heldout": [
            row
            for row in summaries
            if row["method"] == selected
            and row["scope"] == "fixed_candidates"
            and row["evaluation_split"] == "evaluation"
        ],
    }
    (output / "run.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"selected {selected}", flush=True)
    print(f"wrote {output}", flush=True)


if __name__ == "__main__":
    main()
