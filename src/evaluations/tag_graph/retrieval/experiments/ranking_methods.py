"""Run Experiment 6: note-level graph ranking and fusion."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from src.evaluations.evaluation.answer_generation import render_note_body
from src.evaluations.tag_graph.retrieval.experiments.baselines import (
    ATANT_SPLITS,
    BENCHMARKS,
    DEFAULT_INGESTION_MODEL,
    INGESTION_MODELS,
    BenchmarkPaths,
    FixedDate,
    _catalog,
    _load_condition,
)
from src.evaluations.tag_graph.retrieval.experiments.query_normalization import (
    _git_head,
    _gold_units,
    _manifest_identity,
    _sha256,
)
from src.evaluations.tag_graph.retrieval.experiments.ranking import (
    CONCENTRATION_CUTOFFS,
    DETERMINISTIC_PROFILES,
    DEFAULT_CORPUS_VERSION,
    DEFAULT_TOKEN_BUDGETS,
    NOTE_CUTOFFS,
    RankingCondition,
    _budget_metrics,
    _cached_model_revision,
    _gold_notes,
    _load_note_case,
    _portable_path,
    _ranking_metrics,
    _session_metrics,
    load_frozen_candidate_sets_many,
    selected_ranking_scores,
)
from src.evaluations.tag_graph.retrieval.experiments.ranking_features import _split
from src.evaluations.tag_graph.retrieval.experiments.ranking_methods_session import (
    GRAPH_METHODS,
    GraphMethod,
    _graph_score_map,
)
from src.evaluations.tag_graph.retrieval.experiments.tag_text_fusion import _pipe
from src.methods.tag_graph.graph import TagGraph
from src.methods.tag_graph.retrieval.filtering import FusedCandidate
from src.methods.tag_graph.retrieval.method_ranking import (
    positive_candidates,
    rank_score_map,
    reciprocal_rank_fusion,
    weighted_score_fusion,
)
from src.methods.tag_graph.retrieval.neural_ranking import (
    DEFAULT_EMBEDDING_MODELS,
    DEFAULT_MODEL_CACHE,
    MultiFieldEmbeddingRanker,
    minmax_normalize,
)
from src.methods.tag_graph.retrieval.note_ranking import (
    answer_bearing_score,
    temporal_support_score,
)
from src.methods.tag_graph.retrieval.ranking_signals import (
    RankingSignalExtractor,
    normalize_signals,
    weighted_scores,
)


ROOT = Path(__file__).resolve().parents[5]
DEFAULT_OUTPUT_DIR = (
    ROOT
    / "artifacts/evaluation_results/relation_hierarchy_v1/experiments/ranking_methods"
)
GRAPH_WEIGHTS = (.05, .10, .25, .50)


@dataclass(frozen=True)
class GraphCondition:
    name: str
    family: str
    graph_method: str | None = None
    graph_weight: float = 0.0
    fusion: str = "baseline"


def build_conditions() -> tuple[GraphCondition, ...]:
    conditions = [GraphCondition("experiment5_selected", "baseline")]
    for method in GRAPH_METHODS:
        conditions.append(GraphCondition(
            method.name,
            method.family,
            graph_method=method.name,
            graph_weight=1.0,
            fusion="graph_only",
        ))
        for weight in GRAPH_WEIGHTS:
            conditions.append(GraphCondition(
                f"experiment5_plus_{method.name}_{int(weight * 100):02d}",
                "weighted_graph_fusion",
                graph_method=method.name,
                graph_weight=weight,
                fusion="weighted",
            ))
        conditions.append(GraphCondition(
            f"rrf_experiment5_{method.name}",
            "reciprocal_rank_fusion",
            graph_method=method.name,
            fusion="rrf",
        ))
    return tuple(conditions)


def _mean(values: Iterable[float | int | bool | None]) -> float | None:
    clean = [float(value) for value in values if value is not None]
    return statistics.fmean(clean) if clean else None


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        import csv

        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _score_condition(
    condition: GraphCondition,
    baseline: Mapping[str, float],
    graph_scores: Mapping[str, Mapping[str, float]],
) -> dict[str, float]:
    if condition.graph_method is None:
        return dict(baseline)
    secondary = graph_scores[condition.graph_method]
    if condition.fusion == "graph_only":
        return dict(secondary)
    if condition.fusion == "weighted":
        return weighted_score_fusion(
            baseline, secondary, secondary_weight=condition.graph_weight
        )
    if condition.fusion == "rrf":
        return reciprocal_rank_fusion((baseline, secondary))
    raise ValueError(f"unknown graph fusion: {condition.fusion}")


def run_benchmark(
    *,
    benchmark: str,
    split: str | None,
    paths: BenchmarkPaths,
    ranker: MultiFieldEmbeddingRanker,
    conditions: Sequence[GraphCondition],
    budgets: Sequence[int],
    case_limit: int | None,
    query_limit: int | None,
    ranking_condition: RankingCondition,
    budget_encoding: Any,
    frozen_candidates: Mapping[tuple[str, str, str, str], Sequence[str]],
    evaluation_split_filter: str = "all",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], Any]:
    loaded_condition = _load_condition(
        benchmark=benchmark,
        split=split,
        paths=paths,
        case_limit=case_limit,
        query_limit=query_limit,
    )
    expected_keys = {
        (benchmark, split or "all", case.case_id, query.query_id)
        for case in loaded_condition.cases
        for query in loaded_condition.queries_by_case.get(case.case_id, ())
        if (
            evaluation_split_filter == "all"
            or _split(benchmark, split or "all", case.case_id, query.query_id)
            == evaluation_split_filter
        )
    }
    missing_keys = sorted(expected_keys - frozen_candidates.keys())
    if missing_keys:
        examples = ", ".join(str(key) for key in missing_keys[:3])
        raise ValueError(
            f"frozen candidate inputs omit {len(missing_keys)} requested "
            f"queries; examples: {examples}"
        )

    rows: list[dict[str, Any]] = []
    diagnostics: list[dict[str, Any]] = []
    graph_methods = {
        method.name: method
        for method in GRAPH_METHODS
        if any(condition.graph_method == method.name for condition in conditions)
    }

    for case in loaded_condition.cases:
        case_queries = [
            (
                query,
                _split(benchmark, split or "all", case.case_id, query.query_id),
            )
            for query in loaded_condition.queries_by_case.get(case.case_id, ())
        ]
        if evaluation_split_filter != "all":
            case_queries = [
                (query, evaluation_split)
                for query, evaluation_split in case_queries
                if evaluation_split == evaluation_split_filter
            ]
        if not case_queries:
            continue
        note_case = _load_note_case(
            condition=loaded_condition,
            case=case,
            budget_encoding=budget_encoding,
        )
        document_by_id = {
            document.unit_id: document for document in note_case.documents
        }
        ranker.index(note_case.documents)
        token_counts = {
            note.filename: len(
                budget_encoding.encode(render_note_body(note), disallowed_special=())
            )
            for note in note_case.notes
        }
        extractor = RankingSignalExtractor(note_case.documents)

        graph = TagGraph(
            storage_dir=loaded_condition.case_dirs[case.case_id], llm=None
        )
        graph._refresh_engine()
        unit_files = {
            note.filename: (note.path,)
            for note in note_case.notes
        }
        if case.interactions:
            FixedDate.current = max(
                interaction.note_date for interaction in case.interactions
            )
            import src.methods.tag_graph.retrieval as retrieval_package

            retrieval_package.date = FixedDate

        for query, evaluation_split in case_queries:
            gold_notes, note_status, note_details = _gold_notes(
                benchmark=benchmark,
                query=query,
                case=note_case,
                adapter=loaded_condition.adapter,
            )
            gold_sessions, session_status, session_details = _gold_units(
                benchmark=benchmark,
                query=query,
                loaded=note_case.session_units,
                adapter=loaded_condition.adapter,
            )
            shared_started = time.perf_counter()
            key = (benchmark, split or "all", case.case_id, query.query_id)
            candidate_ids = tuple(frozen_candidates[key])
            known_ids = set(note_case.note_sessions)
            unknown_ids = set(candidate_ids) - known_ids
            if unknown_ids:
                raise ValueError(
                    f"frozen candidates for {key} contain unknown notes: "
                    + ", ".join(sorted(unknown_ids))
                )
            provenance = {
                note_id: FusedCandidate(
                    session_id=note_id,
                    matched_by_tags=True,
                    matched_by_body=False,
                    matched_by_facet=False,
                    tier=1,
                )
                for note_id in candidate_ids
            }
            candidate_session_count = len({
                note_case.note_sessions[note_id] for note_id in candidate_ids
            })
            raw = extractor.score_query(query.question, provenance)
            deterministic_all = weighted_scores(
                normalize_signals(raw),
                DETERMINISTIC_PROFILES[ranking_condition.deterministic_profile],
            )
            deterministic = minmax_normalize({
                note_id: deterministic_all[note_id] for note_id in candidate_ids
            })
            timed_fields = ranker.score_fields(query.question, candidate_ids)
            normalized_fields = {
                field: minmax_normalize(scores)
                for field, scores in timed_fields.scores.items()
            }
            baseline_scores = selected_ranking_scores(
                ranking_condition,
                deterministic=deterministic,
                normalized_fields=normalized_fields,
                answer={
                    note_id: answer_bearing_score(document_by_id[note_id].body_text)
                    for note_id in candidate_ids
                },
                temporal={
                    note_id: temporal_support_score(
                        query.question, document_by_id[note_id]
                    )
                    for note_id in candidate_ids
                },
                note_sessions=note_case.note_sessions,
            )
            shared_seconds = time.perf_counter() - shared_started

            graph_scores: dict[str, dict[str, float]] = {}
            graph_seconds: dict[str, float] = {}
            for name, method in graph_methods.items():
                started = time.perf_counter()
                all_scores, method_diagnostics = _graph_score_map(
                    graph=graph,
                    query=query.question,
                    method=method,
                    unit_files=unit_files,
                    file_count=len(note_case.notes),
                )
                graph_seconds[name] = time.perf_counter() - started
                graph_scores[name] = {
                    note_id: all_scores.get(note_id, 0.0)
                    for note_id in candidate_ids
                }
                positive = positive_candidates(graph_scores[name])
                diagnostics.append({
                    "benchmark": benchmark,
                    "benchmark_split": split or "all",
                    "evaluation_split": evaluation_split,
                    "case_id": case.case_id,
                    "query_id": query.query_id,
                    "question_type": query.question_type,
                    "method": name,
                    "candidate_notes": len(candidate_ids),
                    "positive_candidate_notes": len(positive),
                    "positive_fraction": (
                        len(positive) / len(candidate_ids) if candidate_ids else 0.0
                    ),
                    "positive_any_gold": (
                        bool(positive & gold_notes)
                        if note_status == "evaluable" else None
                    ),
                    "maximum_score": max(graph_scores[name].values(), default=0.0),
                    "graph_seconds": graph_seconds[name],
                    **method_diagnostics,
                })

            evaluable = note_status == "evaluable"
            session_evaluable = session_status == "evaluable"
            for condition in conditions:
                started = time.perf_counter()
                scores = _score_condition(condition, baseline_scores, graph_scores)
                ranked = rank_score_map(scores, candidate_ids) if scores else ()
                ranking_seconds = time.perf_counter() - started
                metrics = _ranking_metrics(
                    ranked, gold_notes, token_counts
                ) if evaluable else {
                    "first_gold_note_rank": None,
                    "note_mrr_at_20": None,
                    "all_gold_reachable": None,
                    "last_gold_note_rank": None,
                    "notes_to_all_gold": None,
                    "excess_notes_to_all_gold": None,
                    "all_gold_note_concentration": None,
                    "tokens_to_all_gold": None,
                    "excess_tokens_to_all_gold": None,
                    "all_gold_token_concentration": None,
                    **{
                        f"note_hit_at_{cutoff}": None
                        for cutoff in NOTE_CUTOFFS
                    },
                    **{
                        f"note_recall_at_{cutoff}": None
                        for cutoff in NOTE_CUTOFFS
                    },
                    **{
                        f"note_every_gold_at_{cutoff}": None
                        for cutoff in NOTE_CUTOFFS
                    },
                }
                session_metrics = _session_metrics(
                    ranked, note_case.note_sessions, gold_sessions
                ) if session_evaluable else {
                    "first_gold_session_rank": None,
                    "session_mrr_at_5": None,
                    "session_hit_at_5": None,
                }
                budget_metrics = _budget_metrics(
                    ranked,
                    gold_notes,
                    note_case.note_sessions,
                    token_counts,
                    budgets,
                    evidence_answer_ends=(
                        note_case.evidence_answer_ends
                        if benchmark.startswith("longmemeval") else None
                    ),
                ) if evaluable else {
                    key: None
                    for budget in budgets
                    for key in (
                        f"hit_tokens_{budget}",
                        f"all_gold_tokens_{budget}",
                        f"recall_tokens_{budget}",
                        f"notes_tokens_{budget}",
                        f"sessions_tokens_{budget}",
                        f"used_tokens_{budget}",
                        f"unused_tokens_{budget}",
                        f"repeated_session_fraction_tokens_{budget}",
                    )
                }
                graph_elapsed = (
                    graph_seconds[condition.graph_method]
                    if condition.graph_method is not None else 0.0
                )
                rows.append({
                    "benchmark": benchmark,
                    "benchmark_split": split or "all",
                    "evaluation_split": evaluation_split,
                    "condition": condition.name,
                    "family": condition.family,
                    "graph_method": condition.graph_method or "none",
                    "graph_weight": condition.graph_weight,
                    "fusion": condition.fusion,
                    "case_id": case.case_id,
                    "query_id": query.query_id,
                    "question_type": query.question_type,
                    "question": query.question,
                    "annotation_status": note_status,
                    "annotation_details": _pipe((*note_details, *session_details)),
                    "evaluable": evaluable,
                    "candidate_notes": len(candidate_ids),
                    "candidate_sessions": candidate_session_count,
                    "candidate_any_gold_note": (
                        bool(set(candidate_ids) & gold_notes) if evaluable else None
                    ),
                    "candidate_all_gold_notes": (
                        gold_notes <= set(candidate_ids) if evaluable else None
                    ),
                    "candidate_gold_recall": (
                        len(set(candidate_ids) & gold_notes) / len(gold_notes)
                        if evaluable and gold_notes else None
                    ),
                    "gold_notes": len(gold_notes) if evaluable else None,
                    "gold_note_ids": _pipe(gold_notes),
                    "gold_session_ids": _pipe(gold_sessions),
                    "top_20_note_ids": "|".join(ranked[:20]),
                    "ranked_note_ids": "|".join(ranked),
                    **metrics,
                    **session_metrics,
                    **budget_metrics,
                    "shared_seconds": shared_seconds,
                    "embedding_seconds": timed_fields.elapsed_seconds,
                    "graph_seconds": graph_elapsed,
                    "ranking_seconds": ranking_seconds,
                    "total_seconds": shared_seconds + graph_elapsed + ranking_seconds,
                })
        print(
            f"completed graph ranking {benchmark}:{split or 'all'} "
            f"case={case.case_id}",
            flush=True,
        )
    return rows, diagnostics, loaded_condition


def summarize(
    rows: Sequence[Mapping[str, Any]], budgets: Sequence[int]
) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        for evaluation_split in (str(row["evaluation_split"]), "all"):
            groups[(
                str(row["benchmark"]),
                str(row["condition"]),
                evaluation_split,
            )].append(row)
    output = []
    for (benchmark, condition, evaluation_split), group in sorted(groups.items()):
        evaluable = [row for row in group if row["evaluable"]]
        reachable = [row for row in evaluable if row["all_gold_reachable"]]
        multi_gold = [row for row in evaluable if int(row["gold_notes"] or 0) > 1]
        multi_gold_reachable = [
            row for row in multi_gold if row["all_gold_reachable"]
        ]
        first = group[0]
        summary = {
            "benchmark": benchmark,
            "evidence_target": (
                "any_answer_marker" if benchmark == "atant" else "every_exact_note"
            ),
            "condition": condition,
            "family": first["family"],
            "graph_method": first["graph_method"],
            "graph_weight": first["graph_weight"],
            "fusion": first["fusion"],
            "evaluation_split": evaluation_split,
            "queries": len(group),
            "evaluable_queries": len(evaluable),
            "candidate_any_gold_note": _mean(
                row["candidate_any_gold_note"] for row in evaluable
            ),
            "candidate_all_gold_notes": _mean(
                row["candidate_all_gold_notes"] for row in evaluable
            ),
            "candidate_gold_recall": _mean(
                row["candidate_gold_recall"] for row in evaluable
            ),
            "mean_candidate_notes": _mean(
                row["candidate_notes"] for row in evaluable
            ),
            "mean_candidate_sessions": _mean(
                row["candidate_sessions"] for row in evaluable
            ),
            "note_mrr_at_20": _mean(row["note_mrr_at_20"] for row in evaluable),
            "mean_target_rank": _mean(
                (
                    row["first_gold_note_rank"]
                    if benchmark == "atant" else row["notes_to_all_gold"]
                )
                for row in (
                    evaluable if benchmark == "atant" else reachable
                )
            ),
            "all_gold_reachable": _mean(
                row["all_gold_reachable"] for row in evaluable
            ),
            "mean_notes_to_all_gold": _mean(
                row["notes_to_all_gold"] for row in reachable
            ),
            "mean_excess_notes_to_all_gold": _mean(
                row["excess_notes_to_all_gold"] for row in reachable
            ),
            "mean_all_gold_note_concentration": _mean(
                row["all_gold_note_concentration"] for row in evaluable
            ),
            "multi_gold_queries": len(multi_gold),
            "multi_gold_mean_notes_to_all_gold": _mean(
                row["notes_to_all_gold"] for row in multi_gold_reachable
            ),
            "multi_gold_mean_all_gold_note_concentration": _mean(
                row["all_gold_note_concentration"] for row in multi_gold
            ),
            "session_mrr_at_5": _mean(row["session_mrr_at_5"] for row in evaluable),
            "mean_shared_seconds": _mean(row["shared_seconds"] for row in evaluable),
            "mean_embedding_seconds": _mean(
                row["embedding_seconds"] for row in evaluable
            ),
            "mean_graph_seconds": _mean(row["graph_seconds"] for row in evaluable),
            "mean_ranking_seconds": _mean(row["ranking_seconds"] for row in evaluable),
            "mean_total_seconds": _mean(row["total_seconds"] for row in evaluable),
        }
        for cutoff in NOTE_CUTOFFS:
            summary[f"note_hit_at_{cutoff}"] = _mean(
                row[f"note_hit_at_{cutoff}"] for row in evaluable
            )
            summary[f"note_recall_at_{cutoff}"] = _mean(
                row[f"note_recall_at_{cutoff}"] for row in evaluable
            )
            summary[f"note_every_gold_at_{cutoff}"] = _mean(
                row[f"note_every_gold_at_{cutoff}"] for row in evaluable
            )
            summary[f"target_at_{cutoff}"] = (
                summary[f"note_hit_at_{cutoff}"]
                if benchmark == "atant"
                else summary[f"note_every_gold_at_{cutoff}"]
            )
            summary[f"multi_gold_every_at_{cutoff}"] = _mean(
                row[f"note_every_gold_at_{cutoff}"] for row in multi_gold
            )
        for budget in budgets:
            for prefix in (
                "hit", "all_gold", "recall", "notes", "sessions", "used",
                "unused", "repeated_session_fraction",
            ):
                key = f"{prefix}_tokens_{budget}"
                summary[key] = _mean(row[key] for row in evaluable)
        output.append(summary)
    return output


def select_condition(
    summaries: Sequence[Mapping[str, Any]],
) -> tuple[str, list[dict[str, Any]]]:
    development = [
        row for row in summaries if row["evaluation_split"] == "development"
    ]
    if not development:
        development = [row for row in summaries if row["evaluation_split"] == "all"]
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in development:
        grouped[str(row["condition"])].append(row)
    macro = []
    for condition, group in sorted(grouped.items()):
        exact_group = [row for row in group if row["benchmark"] != "atant"]
        if not exact_group:
            exact_group = group
        macro.append({
        "condition": condition,
        "benchmarks": len(group),
        "exact_evidence_benchmarks": len(exact_group),
        "macro_all_gold_reachable": _mean(
            row["all_gold_reachable"] for row in exact_group
        ),
        "macro_mean_notes_to_all_gold": _mean(
            row["mean_notes_to_all_gold"] for row in exact_group
        ),
        "macro_multi_gold_mean_notes_to_all_gold": _mean(
            row["multi_gold_mean_notes_to_all_gold"] for row in exact_group
        ),
        "macro_all_gold_note_concentration": _mean(
            row["mean_all_gold_note_concentration"] for row in exact_group
        ),
        "macro_multi_gold_note_concentration": _mean(
            row["multi_gold_mean_all_gold_note_concentration"]
            for row in exact_group
        ),
        **{
            f"macro_note_every_gold_at_{cutoff}": _mean(
                row[f"note_every_gold_at_{cutoff}"] for row in exact_group
            )
            for cutoff in CONCENTRATION_CUTOFFS
        },
        "macro_hit_tokens_2048": _mean(
            row["hit_tokens_2048"] for row in group
        ),
        "macro_recall_tokens_2048": _mean(
            row["recall_tokens_2048"] for row in group
        ),
        "macro_all_gold_tokens_2048": _mean(
            row["all_gold_tokens_2048"] for row in group
        ),
        "macro_note_mrr_at_20": _mean(row["note_mrr_at_20"] for row in group),
        "macro_note_hit_at_5": _mean(row["note_hit_at_5"] for row in group),
        })
    if not macro:
        raise ValueError("development split produced no results")

    def negative(value: Any) -> float:
        return -float(value) if value is not None else float("-inf")

    selected = max(macro, key=lambda row: (
        row["macro_all_gold_reachable"] or 0.0,
        negative(row["macro_mean_notes_to_all_gold"]),
        negative(row["macro_multi_gold_mean_notes_to_all_gold"]),
        row["macro_note_every_gold_at_4"] or 0.0,
        row["macro_note_every_gold_at_8"] or 0.0,
        row["macro_note_every_gold_at_12"] or 0.0,
        row["macro_all_gold_note_concentration"] or 0.0,
        row["condition"],
    ))
    return str(selected["condition"]), macro


def _write_report(
    path: Path,
    summaries: Sequence[Mapping[str, Any]],
    selected: str,
) -> None:
    keep = {"experiment5_selected", selected}
    keep.update(method.name for method in GRAPH_METHODS)
    rows = [
        row for row in summaries
        if row["evaluation_split"] == "evaluation"
        and row["condition"] in keep
    ]
    lines = [
        "# Experiment 6: note-level graph ranking",
        "",
        f"Development-selected condition: `{selected}`.",
        "",
        "| Benchmark | Condition | Evidence target | Candidate ceiling | Mean target rank | Target@4 | Target@8 | Target@12 | Target@20 | Target@24 |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['benchmark']} | {row['condition']} | "
            f"{row['evidence_target']} | "
            f"{float(row['candidate_any_gold_note'] if row['benchmark'] == 'atant' else row['all_gold_reachable']):.4f} | "
            f"{float(row['mean_target_rank']):.2f} | "
            f"{float(row['target_at_4']):.4f} | "
            f"{float(row['target_at_8']):.4f} | "
            f"{float(row['target_at_12']):.4f} | "
            f"{float(row['target_at_20']):.4f} | "
            f"{float(row['target_at_24']):.4f} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", action="append", choices=BENCHMARKS)
    parser.add_argument("--condition", action="append")
    parser.add_argument(
        "--ingestion-model",
        choices=INGESTION_MODELS,
        default=DEFAULT_INGESTION_MODEL,
    )
    parser.add_argument("--corpus-version", default=DEFAULT_CORPUS_VERSION)
    parser.add_argument("--corpus-root", type=Path)
    parser.add_argument("--experiment5-selection", type=Path, required=True)
    parser.add_argument(
        "--candidate-results",
        type=Path,
        action="append",
        required=True,
        help="Experiment 3 channel_candidates.csv; repeat for supplemental shards",
    )
    parser.add_argument(
        "--candidate-condition",
        choices=("tags", "tags_gated_facet", "lexical_tags", "dense_tags"),
        default="tags",
    )
    parser.add_argument(
        "--evaluation-split",
        choices=("all", "development", "evaluation"),
        default="all",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--model", default=DEFAULT_EMBEDDING_MODELS[0])
    parser.add_argument("--model-cache", type=Path, default=DEFAULT_MODEL_CACHE)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--token-budget", action="append", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--query-limit", type=int)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    import tiktoken

    args = parse_args(argv)
    selection = json.loads(args.experiment5_selection.read_text(encoding="utf-8"))
    if selection.get("ingestion_model") != args.ingestion_model:
        raise SystemExit(
            "Experiment 5 selection ingestion model does not match this run"
        )
    ranking_condition = RankingCondition(**selection["configuration"])
    all_conditions = build_conditions()
    chosen = frozenset(args.condition or ())
    unknown = chosen - {condition.name for condition in all_conditions}
    if unknown:
        raise SystemExit(f"unknown conditions: {', '.join(sorted(unknown))}")
    conditions = tuple(
        condition for condition in all_conditions
        if not chosen or condition.name in chosen
    )
    budgets = tuple(sorted(set(args.token_budget or DEFAULT_TOKEN_BUDGETS)))
    benchmarks = tuple(args.benchmark or BENCHMARKS)
    case_limit = 1 if args.smoke else args.limit
    query_limit = 5 if args.smoke else args.query_limit
    frozen_candidates = load_frozen_candidate_sets_many(
        args.candidate_results,
        condition=args.candidate_condition,
        expected_ingestion_model=args.ingestion_model,
    )
    catalog = _catalog(args.corpus_version, args.corpus_root, args.ingestion_model)
    budget_encoding = tiktoken.get_encoding("o200k_base")
    ranker = MultiFieldEmbeddingRanker(
        args.model,
        fields=("tags", "body", "combined"),
        device=args.device,
        cache_dir=args.model_cache,
        local_files_only=not args.allow_download,
    )

    rows: list[dict[str, Any]] = []
    diagnostics: list[dict[str, Any]] = []
    identities: dict[str, Any] = {}
    datasets: dict[str, str] = {}
    for benchmark in benchmarks:
        datasets[benchmark] = _sha256(catalog[benchmark].dataset)
        splits: tuple[str | None, ...] = ATANT_SPLITS if benchmark == "atant" else (None,)
        case_dirs: list[Path] = []
        for split in splits:
            benchmark_rows, benchmark_diagnostics, loaded = run_benchmark(
                benchmark=benchmark,
                split=split,
                paths=catalog[benchmark],
                ranker=ranker,
                conditions=conditions,
                budgets=budgets,
                case_limit=case_limit,
                query_limit=query_limit,
                ranking_condition=ranking_condition,
                budget_encoding=budget_encoding,
                frozen_candidates=frozen_candidates,
                evaluation_split_filter=args.evaluation_split,
            )
            rows.extend(benchmark_rows)
            diagnostics.extend(benchmark_diagnostics)
            case_dirs.extend(loaded.case_dirs.values())
        identities[benchmark] = _manifest_identity(case_dirs)

    for collection in (rows, diagnostics):
        for row in collection:
            row["ingestion_model"] = args.ingestion_model
    summaries = summarize(rows, budgets)
    for row in summaries:
        row["ingestion_model"] = args.ingestion_model
    selected, development = select_condition(summaries)
    for row in development:
        row["ingestion_model"] = args.ingestion_model
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for stale_name in ("development_macro.csv", "diagnostics.csv", "conditions.csv"):
        (args.output_dir / stale_name).unlink(missing_ok=True)
    bulky = {
        "question", "annotation_details", "gold_note_ids", "gold_session_ids",
        "top_20_note_ids", "ranked_note_ids",
    }
    graph_only = {method.name for method in GRAPH_METHODS}
    compact_rows = [
        {key: value for key, value in row.items() if key not in bulky}
        for row in rows
        if row["evaluation_split"] == "development"
        or row["condition"] in {"experiment5_selected", selected, *graph_only}
    ]
    _write_csv(args.output_dir / "per_query.csv", compact_rows)
    _write_csv(
        args.output_dir / "selected_per_query.csv",
        [row for row in rows if row["condition"] == selected],
    )
    _write_csv(args.output_dir / "summary.csv", summaries)
    _write_csv(args.output_dir / "development_selection.csv", development)
    _write_csv(args.output_dir / "graph_diagnostics.csv", diagnostics)
    _write_report(args.output_dir / "summary.md", summaries, selected)
    selected_condition = next(
        condition for condition in conditions if condition.name == selected
    )
    (args.output_dir / "selected.json").write_text(json.dumps({
        "ingestion_model": args.ingestion_model,
        "experiment5_selection": str(args.experiment5_selection.resolve()),
        "experiment5_configuration": ranking_condition.__dict__,
        "condition": selected,
        "configuration": selected_condition.__dict__,
        "selection_rule": [
            "macro_all_gold_reachable",
            "minimum_macro_mean_notes_to_all_gold",
            "minimum_macro_multi_gold_mean_notes_to_all_gold",
            "macro_note_every_gold_at_4",
            "macro_note_every_gold_at_8",
            "macro_note_every_gold_at_12",
            "macro_all_gold_note_concentration",
        ],
        "primary_objective": "minimum mean rank of the final gold note",
        "exact_evidence_selection_benchmarks": [
            benchmark for benchmark in benchmarks if benchmark != "atant"
        ],
        "atant_selection_role": "secondary answer-marker Hit@k diagnostic",
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (args.output_dir / "run.json").write_text(json.dumps({
        "experiment": "ranking_methods",
        "retrieval_unit": "note",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_head": _git_head(),
        "corpus_version": args.corpus_version,
        "ingestion_model": args.ingestion_model,
        "evaluation_split_filter": args.evaluation_split,
        "experiment5_selection": str(args.experiment5_selection.resolve()),
        "experiment5_configuration": ranking_condition.__dict__,
        "benchmarks": benchmarks,
        "dataset_sha256": datasets,
        "manifest_identity": identities,
        "model": args.model,
        "model_parameter_count": ranker.parameter_count,
        "model_revision": _cached_model_revision(args.model, args.model_cache),
        "model_cache": str(args.model_cache.resolve()),
        "device": args.device,
        "local_files_only": not args.allow_download,
        "max_sequence_length": ranker.max_sequence_length,
        "token_budgets": budgets,
        "note_cutoffs": NOTE_CUTOFFS,
        "budget_tokenizer": "o200k_base",
        "token_accounting": "note body only; generated tag/date heading excluded",
        "candidate_results": [
            _portable_path(path) for path in args.candidate_results
        ],
        "candidate_results_sha256": [
            _sha256(path) for path in args.candidate_results
        ],
        "candidate_condition": args.candidate_condition,
        "conditions": [condition.__dict__ for condition in conditions],
        "selected_condition": selected,
        "case_limit": case_limit,
        "query_limit": query_limit,
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"selected {selected}")
    print(f"wrote {args.output_dir}")


if __name__ == "__main__":
    main()
