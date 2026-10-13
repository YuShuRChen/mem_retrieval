"""Run Experiment 5: rank one frozen candidate set with auditable signals."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.benchmarks.contracts import BenchmarkCase, BenchmarkQuery
from src.evaluations.tag_graph.retrieval.experiments.baselines import (
    ATANT_SPLITS,
    BENCHMARKS,
    BenchmarkPaths,
    LoadedCondition,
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
from src.evaluations.tag_graph.retrieval.experiments.tag_text_fusion import (
    _mean,
    _pipe,
    _write_csv,
)
from src.methods.tag_graph.canonical import TAG_PATTERN
from src.methods.tag_graph.retrieval.features import build_session_features
from src.methods.tag_graph.retrieval.filtering import (
    SessionFilter,
    expand_candidates_by_facet,
    facet_candidate_ids,
    fuse_candidate_channels,
    infer_query_facets,
)
from src.methods.tag_graph.retrieval.ranking_signals import (
    RankingDocument,
    RankingSignalExtractor,
    normalize_signals,
    rank_candidates,
    rank_candidates_diverse,
    weighted_scores,
)
from src.methods.tag_graph.retrieval.tag_candidates import build_tag_nodes, candidate_sessions
from src.methods.tag_graph.retrieval.tag_matching import TAG_MATCHING_CONFIGS, rank_tag_matches


ROOT = Path(__file__).resolve().parents[5]
DEFAULT_CORPUS_VERSION = "relation_hierarchy_v1"
DEFAULT_OUTPUT_DIR = ROOT / "artifacts/evaluation_results/relation_hierarchy_v1/experiments/ranking_features"
SIGNAL_NAMES = (
    "body_overlap", "body_idf", "bm25", "phrase_match", "exact_rare_term",
    "focus", "tag_overlap", "tag_idf", "tag_specificity", "facet_match",
    "source_priority", "channel_agreement", "recency", "query_recency",
    "entity_match", "date_match", "concept_proximity", "status_match",
    "supersession",
)


@dataclass(frozen=True)
class RankingCondition:
    name: str
    weights: Mapping[str, float]
    family: str
    selectable: bool = True
    diversity_penalty: float = 0.0


LEXICAL_GROUP = {
    "body_idf": .40,
    "bm25": .35,
    "exact_rare_term": .15,
    "phrase_match": .05,
    "focus": .05,
}
TAG_GROUP = {"tag_idf": .65, "tag_specificity": .25, "facet_match": .10}
PROVENANCE_GROUP = {"source_priority": .80, "channel_agreement": .20}
STRUCTURED_GROUP = {
    "entity_match": .25,
    "date_match": .25,
    "concept_proximity": .25,
    "status_match": .125,
    "supersession": .125,
}


def _combine_groups(
    lexical: float,
    tag: float,
    provenance: float,
    structured: float,
    temporal: float,
) -> dict[str, float]:
    base_scale = 1 - temporal
    weights: dict[str, float] = {}
    for group_weight, group in (
        (lexical, LEXICAL_GROUP),
        (tag, TAG_GROUP),
        (provenance, PROVENANCE_GROUP),
        (structured, STRUCTURED_GROUP),
    ):
        for name, within_group in group.items():
            weights[name] = weights.get(name, 0.0) + base_scale * group_weight * within_group
    if temporal:
        weights["query_recency"] = temporal
    return {name: weight for name, weight in weights.items() if weight}


def build_weight_grid_conditions() -> tuple[RankingCondition, ...]:
    """Coarse simplex over four signal groups, with and without temporal cues."""
    conditions = []
    for lexical_steps in range(5):
        for tag_steps in range(5 - lexical_steps):
            for provenance_steps in range(5 - lexical_steps - tag_steps):
                structured_steps = 4 - lexical_steps - tag_steps - provenance_steps
                if lexical_steps + tag_steps == 0:
                    continue
                group_steps = (
                    lexical_steps,
                    tag_steps,
                    provenance_steps,
                    structured_steps,
                )
                for temporal in (0.0, 0.10):
                    lexical, tag, provenance, structured = (
                        step / 4 for step in group_steps
                    )
                    name = (
                        f"grid_l{lexical_steps * 25}_t{tag_steps * 25}_"
                        f"p{provenance_steps * 25}_s{structured_steps * 25}_"
                        f"qtime{int(temporal * 100)}"
                    )
                    conditions.append(RankingCondition(
                        name,
                        _combine_groups(
                            lexical, tag, provenance, structured, temporal
                        ),
                        "systematic_weight_grid",
                    ))
    return tuple(conditions)


def build_conditions() -> tuple[RankingCondition, ...]:
    singles = tuple(
        RankingCondition(name, {name: 1.0}, "single", name not in {"recency"})
        for name in SIGNAL_NAMES
    )
    combinations = (
        RankingCondition("text_combined", {
            "body_idf": .35, "bm25": .35, "exact_rare_term": .15,
            "phrase_match": .10, "focus": .05,
        }, "combination"),
        RankingCondition("tag_combined", {
            "tag_idf": .55, "tag_specificity": .25, "facet_match": .20,
        }, "combination"),
        RankingCondition("body25_tag75", {"body_idf": .25, "tag_idf": .75}, "weight_sweep"),
        RankingCondition("body50_tag50", {"body_idf": .50, "tag_idf": .50}, "weight_sweep"),
        RankingCondition("body75_tag25", {"body_idf": .75, "tag_idf": .25}, "weight_sweep"),
        RankingCondition("balanced_source0", {
            "body_idf": .25, "bm25": .20, "tag_idf": .30,
            "tag_specificity": .10, "exact_rare_term": .10,
            "channel_agreement": .05,
        }, "source_weight_sweep"),
        RankingCondition("balanced_source10", {
            "body_idf": .225, "bm25": .18, "tag_idf": .27,
            "tag_specificity": .09, "exact_rare_term": .09,
            "channel_agreement": .045, "source_priority": .10,
        }, "source_weight_sweep"),
        RankingCondition("balanced_source25", {
            "body_idf": .1875, "bm25": .15, "tag_idf": .225,
            "tag_specificity": .075, "exact_rare_term": .075,
            "channel_agreement": .0375, "source_priority": .25,
        }, "source_weight_sweep"),
        RankingCondition("balanced_source50", {
            "body_idf": .125, "bm25": .10, "tag_idf": .15,
            "tag_specificity": .05, "exact_rare_term": .05,
            "channel_agreement": .025, "source_priority": .50,
        }, "source_weight_sweep"),
        RankingCondition("balanced_query_recency10", {
            "body_idf": .2025, "bm25": .162, "tag_idf": .243,
            "tag_specificity": .081, "exact_rare_term": .081,
            "channel_agreement": .0405, "source_priority": .09,
            "query_recency": .10,
        }, "temporal"),
        RankingCondition("balanced_recency10", {
            "body_idf": .2025, "bm25": .162, "tag_idf": .243,
            "tag_specificity": .081, "exact_rare_term": .081,
            "channel_agreement": .0405, "source_priority": .09,
            "recency": .10,
        }, "temporal", False),
        RankingCondition(
            "balanced_source25_diversity10",
            {
                "body_idf": .1875, "bm25": .15, "tag_idf": .225,
                "tag_specificity": .075, "exact_rare_term": .075,
                "channel_agreement": .0375, "source_priority": .25,
            },
            "diversity",
            diversity_penalty=.10,
        ),
        RankingCondition(
            "balanced_source25_diversity25",
            {
                "body_idf": .1875, "bm25": .15, "tag_idf": .225,
                "tag_specificity": .075, "exact_rare_term": .075,
                "channel_agreement": .0375, "source_priority": .25,
            },
            "diversity",
            diversity_penalty=.25,
        ),
    )
    selected_grid_weights = _combine_groups(.25, .25, 0.0, .50, 0.0)
    structured_ablation_conditions = tuple(
        RankingCondition(
            f"selected_grid_without_{signal}",
            {
                name: weight
                for name, weight in selected_grid_weights.items()
                if name != signal
            },
            "selected_structured_ablation",
            selectable=False,
        )
        for signal in (
            "entity_match",
            "date_match",
            "concept_proximity",
            "status_match",
            "supersession",
        )
    )
    selected_diversity_conditions = (
        RankingCondition(
            "selected_grid_diversity10",
            selected_grid_weights,
            "selected_diversity",
            selectable=False,
            diversity_penalty=.10,
        ),
        RankingCondition(
            "selected_grid_diversity25",
            selected_grid_weights,
            "selected_diversity",
            selectable=False,
            diversity_penalty=.25,
        ),
    )
    return (
        RankingCondition("random", {}, "control", False),
        *singles,
        *combinations,
        *build_weight_grid_conditions(),
        *structured_ablation_conditions,
        *selected_diversity_conditions,
    )


def _split(benchmark: str, split: str, case_id: str, query_id: str) -> str:
    del query_id  # Keep every query from one memory case on the same side.
    digest = hashlib.sha256(
        f"taggraph-ranking-v1\0{benchmark}\0{split}\0{case_id}".encode()
    ).digest()
    return "development" if int.from_bytes(digest[:8], "big") / 2**64 < .30 else "evaluation"


def _documents(case: BenchmarkCase, loaded: Any) -> tuple[RankingDocument, ...]:
    source_times = {interaction.source_id: interaction.occurred_at for interaction in case.interactions}
    documents = []
    for unit in loaded.units:
        bodies = []
        tag_paths: set[str] = set()
        faceted: set[str] = set()
        times = []
        for note in unit.notes:
            header, separator, body = note.text.partition("\n")
            bodies.append(body if separator else "")
            for match in TAG_PATTERN.finditer(header):
                path = match.group(2)
                if path != "n/a":
                    tag_paths.add(path)
                    faceted.add(f"{match.group(1) or 'extra'}:{path}")
            if note.source_id in source_times:
                times.append(source_times[note.source_id])
        documents.append(RankingDocument(
            unit_id=unit.unit_id,
            body_text="\n".join(bodies),
            tag_paths=frozenset(tag_paths),
            faceted_tag_paths=frozenset(faceted),
            occurred_at=max(times) if times else None,
        ))
    return tuple(documents)


def _random_scores(query_key: str, unit_ids: Sequence[str]) -> dict[str, float]:
    return {
        unit_id: int.from_bytes(hashlib.sha256(f"{query_key}\0{unit_id}".encode()).digest()[:8], "big") / 2**64
        for unit_id in unit_ids
    }


def _metrics(ranked: Sequence[str], gold: frozenset[str], k: int = 5) -> dict[str, Any]:
    top = frozenset(ranked[:k])
    first = next((index for index, unit_id in enumerate(ranked, 1) if unit_id in gold), None)
    return {
        "first_gold_rank": first,
        "mrr_at_5": 1 / first if first is not None and first <= 5 else 0.0,
        "hit_at_1": bool(ranked[:1] and ranked[0] in gold),
        "hit_at_3": bool(top & gold) if k == 3 else bool(frozenset(ranked[:3]) & gold),
        "hit_at_5": bool(top & gold),
        "recall_at_5": len(top & gold) / len(gold) if gold else None,
        "all_gold_at_5": gold <= top if gold else None,
    }


def run_benchmark(
    *, benchmark: str, split: str | None, paths: BenchmarkPaths,
    conditions: Sequence[RankingCondition], case_limit: int | None,
    query_limit: int | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], LoadedCondition]:
    loaded_condition = _load_condition(
        benchmark=benchmark, split=split, paths=paths,
        case_limit=case_limit, query_limit=query_limit,
    )
    rows: list[dict[str, Any]] = []
    score_rows: list[dict[str, Any]] = []
    for case in loaded_condition.cases:
        loaded = _load_case_units(condition=loaded_condition, case=case)
        features = build_session_features(loaded.units)
        nodes = build_tag_nodes(features)
        body_filter = SessionFilter(features, normalization="morphological")
        extractor = RankingSignalExtractor(_documents(case, loaded))
        for query in loaded_condition.queries_by_case.get(case.case_id, ()):
            gold, status, details = _gold_units(
                benchmark=benchmark, query=query, loaded=loaded,
                adapter=loaded_condition.adapter,
            )
            started = time.perf_counter()
            ranked_tags = rank_tag_matches(
                query.question, nodes,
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
            raw = extractor.score_query(query.question, fused.provenance)
            normalized = normalize_signals(raw)
            candidate_ids = fused.candidate_ids
            query_key = f"{benchmark}:{split or 'all'}:{case.case_id}:{query.query_id}"
            elapsed = time.perf_counter() - started
            evaluable = status == "evaluable"
            for unit_id in sorted(candidate_ids):
                score_rows.append({
                    "benchmark": benchmark, "split": split or "all",
                    "case_id": case.case_id, "query_id": query.query_id,
                    "unit_id": unit_id, "is_gold": unit_id in gold if evaluable else None,
                    **{f"raw_{name}": raw[unit_id].as_dict()[name] for name in SIGNAL_NAMES},
                    **{f"normalized_{name}": normalized[unit_id][name] for name in SIGNAL_NAMES},
                })
            for condition in conditions:
                scores = (
                    _random_scores(query_key, tuple(raw))
                    if condition.name == "random"
                    else weighted_scores(normalized, condition.weights)
                )
                ranked = (
                    rank_candidates_diverse(
                        scores,
                        candidate_ids,
                        {
                            unit_id: extractor.signatures[unit_id]
                            for unit_id in candidate_ids
                        },
                        penalty=condition.diversity_penalty,
                        similarities=extractor.similarities,
                    )
                    if condition.diversity_penalty
                    else rank_candidates(scores, candidate_ids)
                )
                metric = _metrics(ranked, gold) if evaluable else {
                    "first_gold_rank": None, "mrr_at_5": None,
                    "hit_at_1": None, "hit_at_3": None, "hit_at_5": None,
                    "recall_at_5": None, "all_gold_at_5": None,
                }
                rows.append({
                    "benchmark": benchmark, "benchmark_split": split or "all",
                    "evaluation_split": _split(benchmark, split or "all", case.case_id, query.query_id),
                    "condition": condition.name, "family": condition.family,
                    "selectable": condition.selectable,
                    "weights": json.dumps(condition.weights, sort_keys=True),
                    "diversity_penalty": condition.diversity_penalty,
                    "candidate_unit": "note" if benchmark == "atant" else "session",
                    "case_id": case.case_id, "query_id": query.query_id,
                    "question_type": query.question_type, "question": query.question,
                    "annotation_status": status, "annotation_details": _pipe(details),
                    "evaluable": evaluable, "total_units": len(loaded.units),
                    "candidate_units": len(candidate_ids),
                    "candidate_any_gold": bool(candidate_ids & gold) if evaluable else None,
                    "candidate_all_gold": gold <= candidate_ids if evaluable else None,
                    "gold_units": len(gold) if evaluable else None,
                    "gold_unit_ids": _pipe(gold), "top_5_unit_ids": _pipe(ranked[:5]),
                    "top_5_ordered": "|".join(ranked[:5]),
                    **metric, "elapsed_seconds": elapsed,
                })
    return rows, score_rows, loaded_condition


def summarize(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(str(row["benchmark"]), str(row["condition"]), str(row["evaluation_split"]))].append(row)
        groups[(str(row["benchmark"]), str(row["condition"]), "all")].append(row)
    output = []
    for (benchmark, condition, evaluation_split), group in sorted(groups.items()):
        evaluable = [row for row in group if row["evaluable"]]
        output.append({
            "benchmark": benchmark, "condition": condition,
            "family": group[0]["family"], "evaluation_split": evaluation_split,
            "queries": len(group), "evaluable_queries": len(evaluable),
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


def select_condition(
    summaries: Sequence[Mapping[str, Any]], conditions: Sequence[RankingCondition]
) -> tuple[str, list[dict[str, Any]]]:
    selectable = {condition.name for condition in conditions if condition.selectable}
    by_name = {condition.name: condition for condition in conditions}
    dev = [row for row in summaries if row["evaluation_split"] == "development" and row["condition"] in selectable]
    if not dev:
        # A one-case smoke run can place its only case on the evaluation side.
        dev = [
            row for row in summaries
            if row["evaluation_split"] == "all"
            and row["condition"] in selectable
        ]
    by_condition: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in dev:
        by_condition[str(row["condition"])].append(row)
    macro = [{
        "condition": condition,
        "benchmarks": len(group),
        "macro_mrr_at_5": _mean(row["mrr_at_5"] for row in group),
        "macro_recall_at_5": _mean(row["recall_at_5"] for row in group),
        "macro_hit_at_1": _mean(row["hit_at_1"] for row in group),
    } for condition, group in sorted(by_condition.items())]
    selected = max(macro, key=lambda row: (
        row["macro_mrr_at_5"], row["macro_recall_at_5"], row["macro_hit_at_1"],
        -by_name[str(row["condition"])].weights.get("source_priority", 0.0),
        -by_name[str(row["condition"])].diversity_penalty,
        row["condition"],
    ))["condition"]
    return str(selected), macro


def _write_summary(path: Path, rows: Sequence[Mapping[str, Any]], selected: str) -> None:
    heldout = [row for row in rows if row["evaluation_split"] == "evaluation"]
    columns = ("benchmark", "condition", "evaluable_queries", "mrr_at_5", "hit_at_1", "hit_at_5", "recall_at_5", "all_gold_at_5")
    lines = ["# Ranking features and weights", "", f"Development-selected condition: `{selected}`.", "", "| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    for row in heldout:
        if row["condition"] in {"random", *SIGNAL_NAMES, "text_combined", "tag_combined", "body50_tag50", selected}:
            values = [f"{row[c]:.4f}" if isinstance(row[c], float) else str(row[c]) for c in columns]
            lines.append("| " + " | ".join(values) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", action="append", choices=BENCHMARKS)
    parser.add_argument("--condition", action="append")
    parser.add_argument("--corpus-version", default=DEFAULT_CORPUS_VERSION)
    parser.add_argument("--corpus-root", type=Path)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--query-limit", type=int)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    all_conditions = build_conditions()
    chosen = frozenset(args.condition or ())
    unknown = chosen - {condition.name for condition in all_conditions}
    if unknown:
        raise SystemExit(f"unknown conditions: {', '.join(sorted(unknown))}")
    conditions = tuple(condition for condition in all_conditions if not chosen or condition.name in chosen)
    if not any(condition.selectable for condition in conditions):
        raise SystemExit("at least one selectable condition is required")
    benchmarks = tuple(args.benchmark or BENCHMARKS)
    case_limit = 1 if args.smoke else args.limit
    query_limit = 5 if args.smoke else args.query_limit
    catalog = _catalog(args.corpus_version, args.corpus_root)
    rows: list[dict[str, Any]] = []
    score_rows: list[dict[str, Any]] = []
    identities: dict[str, Any] = {}
    for benchmark in benchmarks:
        splits: tuple[str | None, ...] = ATANT_SPLITS if benchmark == "atant" else (None,)
        case_dirs: list[Path] = []
        for split in splits:
            condition_rows, condition_scores, loaded = run_benchmark(
                benchmark=benchmark, split=split, paths=catalog[benchmark],
                conditions=conditions, case_limit=case_limit, query_limit=query_limit,
            )
            rows.extend(condition_rows); score_rows.extend(condition_scores)
            case_dirs.extend(loaded.case_dirs.values())
            print(f"completed {benchmark}:{split or 'all'} queries={len(condition_rows)//len(conditions)}", flush=True)
        identities[benchmark] = _manifest_identity(case_dirs)
    summaries = summarize(rows)
    selected, macro = select_condition(summaries, conditions)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    _write_csv(output / "summary.csv", summaries)
    _write_csv(output / "development_macro.csv", macro)
    normalized_query_fields = {
        "question", "question_type", "annotation_status", "annotation_details",
        "evaluable", "gold_unit_ids", "gold_units", "candidate_unit",
        "total_units", "candidate_units", "candidate_any_gold",
        "candidate_all_gold", "family", "selectable", "weights",
        "diversity_penalty", "top_5_unit_ids",
    }
    _write_csv(output / "per_query.csv", [
        {key: value for key, value in row.items() if key not in normalized_query_fields}
        for row in rows
    ])
    _write_csv(output / "candidate_scores.csv", score_rows)
    _write_csv(output / "conditions.csv", [
        {
            "condition": condition.name,
            "family": condition.family,
            "selectable": condition.selectable,
            "weights": json.dumps(condition.weights, sort_keys=True),
            "diversity_penalty": condition.diversity_penalty,
        }
        for condition in conditions
    ])
    query_rows = []
    seen = set()
    for row in rows:
        key = (row["benchmark"], row["benchmark_split"], row["case_id"], row["query_id"])
        if key not in seen:
            seen.add(key); query_rows.append({k: row[k] for k in (
                "benchmark", "benchmark_split", "evaluation_split", "case_id",
                "query_id", "question_type", "question", "annotation_status",
                "annotation_details", "evaluable", "candidate_unit", "total_units",
                "candidate_units", "candidate_any_gold", "candidate_all_gold",
                "gold_units", "gold_unit_ids",
            )})
    _write_csv(output / "queries.csv", query_rows)
    _write_summary(output / "summary.md", summaries, selected)
    manifest = {
        "status": "smoke" if args.smoke else "complete",
        "experiment": "taggraph_ranking_features_v2",
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_head(), "implementation_sha256": _sha256(Path(__file__).resolve()),
        "dependency_sha256": {"ranking_signals.py": _sha256(ROOT / "src/methods/tag_graph/retrieval/ranking_signals.py")},
        "corpus_version": args.corpus_version, "benchmarks": benchmarks,
        "base_filter": "experiment_3_two_tier_body_o1_facet_if_empty",
        "development_fraction": .30, "split_seed": "taggraph-ranking-v1",
        "selection_rule": "maximum macro development MRR@5, then recall@5, then hit@1, then lower source-priority and diversity weights",
        "selected_condition": selected,
        "conditions": [{"name": c.name, "family": c.family, "weights": c.weights, "selectable": c.selectable, "diversity_penalty": c.diversity_penalty} for c in conditions],
        "ranking_cutoff": 5, "case_limit": case_limit, "query_limit": query_limit,
        "rows": len(rows), "candidate_score_rows": len(score_rows),
        "datasets": {benchmark: {"path": str(catalog[benchmark].dataset), "sha256": _sha256(catalog[benchmark].dataset), "corpus": str(catalog[benchmark].corpus), "identity": identities[benchmark]} for benchmark in benchmarks},
        "development_macro": macro,
        "selected_heldout": [row for row in summaries if row["condition"] == selected and row["evaluation_split"] == "evaluation"],
    }
    (output / "run.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"selected {selected}", flush=True)
    print(f"wrote {output}", flush=True)


if __name__ == "__main__":
    main()
