"""Analyze held-out LoCoMo misses from the selected Experiment 7 pipeline."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from src.evaluations.tag_graph.retrieval.experiments.baselines import FixedDate, _catalog, _load_condition
from src.evaluations.tag_graph.retrieval.experiments.query_normalization import _git_head, _manifest_identity, _sha256
from src.evaluations.tag_graph.retrieval.experiments.ranking import DEFAULT_CORPUS_VERSION, DETERMINISTIC_WEIGHTS, _cached_model_revision, _load_note_case
from src.evaluations.tag_graph.retrieval.experiments.ranking_methods_session import GRAPH_METHODS, _graph_score_map
from src.methods.tag_graph.graph import TagGraph
from src.methods.tag_graph.retrieval.filtering import filter_tokens
from src.methods.tag_graph.retrieval.method_ranking import rank_score_map, weighted_score_fusion
from src.methods.tag_graph.retrieval.neural_ranking import DEFAULT_EMBEDDING_MODELS, DEFAULT_MODEL_CACHE, MultiFieldEmbeddingRanker, minmax_normalize
from src.methods.tag_graph.retrieval.note_ranking import TEMPORAL_TERMS, add_session_prior, answer_bearing_score
from src.methods.tag_graph.retrieval.ranking_signals import RankingSignalExtractor, normalize_signals, weighted_scores


ROOT = Path(__file__).resolve().parents[5]
DEFAULT_RESULTS = ROOT / "artifacts/evaluation_results/relation_hierarchy_v1/experiments/filter_rank_interaction/per_query.csv"
DEFAULT_OUTPUT = ROOT / "artifacts/evaluation_results/relation_hierarchy_v1/experiments/failure_analysis"
SELECTED = "all_notes__experiment6__flat"
BASELINE = "frozen_facet_if_empty__experiment5__flat"


@dataclass(frozen=True)
class FailureClass:
    outcome: str
    rank_band: str


def classify_failure(
    *,
    first_rank: int,
    recovered_at_4096: bool,
    minimum_gold_tokens: int,
) -> FailureClass:
    if minimum_gold_tokens > 2048:
        outcome = "gold_note_exceeds_budget"
    elif recovered_at_4096:
        outcome = "recovered_by_4096"
    elif first_rank <= 20:
        outcome = "top20_displaced_by_token_cost"
    else:
        outcome = "ranked_below_4096_context"
    rank_band = (
        "1-20" if first_rank <= 20 else
        "21-50" if first_rank <= 50 else
        "51-100" if first_rank <= 100 else
        "101+"
    )
    return FailureClass(outcome, rank_band)


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _mean(values: Iterable[float | int]) -> float | None:
    values = list(values)
    return statistics.fmean(values) if values else None


def _rank(scores: Mapping[str, float], gold: frozenset[str]) -> int:
    ranked = rank_score_map(scores, scores)
    return next(i for i, note_id in enumerate(ranked, 1) if note_id in gold)


def _best_score(scores: Mapping[str, float], gold: frozenset[str]) -> float:
    return max((scores[note_id] for note_id in gold), default=0.0)


def analyze(
    *,
    results_path: Path,
    corpus_version: str,
    corpus_root: Path | None,
    model: str,
    model_cache: Path,
    device: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    saved = _read_rows(results_path)
    indexed = {
        (row["case_id"], row["query_id"], row["condition"]): row
        for row in saved
        if row["benchmark"] == "locomo"
        and row["evaluation_split"] == "evaluation"
        and row["evaluable"] == "True"
    }
    selected_rows = {
        (case_id, query_id): row
        for (case_id, query_id, condition), row in indexed.items()
        if condition == SELECTED
    }
    misses = {
        key: row for key, row in selected_rows.items()
        if row["hit_tokens_2048"] != "True"
    }

    paths = _catalog(corpus_version, corpus_root)["locomo"]
    loaded = _load_condition(
        benchmark="locomo", split=None, paths=paths,
        case_limit=None, query_limit=None,
    )
    ranker = MultiFieldEmbeddingRanker(
        model,
        fields=("combined",),
        device=device,
        cache_dir=model_cache,
        local_files_only=True,
    )
    localized_method = next(
        method for method in GRAPH_METHODS if method.name == "localized_no_siblings"
    )
    output: list[dict[str, Any]] = []

    for case in loaded.cases:
        case_misses = {
            query_id: row for (case_id, query_id), row in misses.items()
            if case_id == case.case_id
        }
        if not case_misses:
            continue
        note_case = _load_note_case(condition=loaded, case=case)
        documents = {document.unit_id: document for document in note_case.documents}
        note_ids = tuple(sorted(documents))
        ranker.index(note_case.documents)
        extractor = RankingSignalExtractor(note_case.documents)
        graph = TagGraph(storage_dir=loaded.case_dirs[case.case_id], llm=None)
        graph._refresh_engine()
        unit_files = {note.filename: (note.path,) for note in note_case.notes}
        if case.interactions:
            FixedDate.current = max(item.note_date for item in case.interactions)
            import src.methods.tag_graph.retrieval as retrieval_package
            retrieval_package.date = FixedDate
        token_counts = {
            note_id: ranker.token_count(
                f"Tags: {' | '.join(sorted(document.tag_paths))}\nNote: {document.body_text}"
            )
            for note_id, document in documents.items()
        }
        queries = {
            query.query_id: query
            for query in loaded.queries_by_case.get(case.case_id, ())
        }
        for query_id, saved_row in case_misses.items():
            query = queries[query_id]
            gold = frozenset(filter(None, saved_row["gold_note_ids"].split("|")))
            raw = extractor.score_query(query.question, {})
            deterministic = minmax_normalize(weighted_scores(
                normalize_signals(raw), DETERMINISTIC_WEIGHTS
            ))
            semantic = minmax_normalize(
                ranker.score_fields(query.question, note_ids).scores["combined"]
            )
            base = {
                note_id: .5 * deterministic[note_id] + .5 * semantic[note_id]
                for note_id in note_ids
            }
            experiment5 = add_session_prior(
                base, note_case.note_sessions, weight=.5, mode="max"
            )
            localized, _ = _graph_score_map(
                graph=graph,
                query=query.question,
                method=localized_method,
                unit_files=unit_files,
                file_count=len(note_ids),
            )
            experiment6 = weighted_score_fusion(
                experiment5, localized, secondary_weight=.05
            )
            final_ranked = rank_score_map(experiment6, note_ids)
            first_rank = next(
                index for index, note_id in enumerate(final_ranked, 1)
                if note_id in gold
            )
            if first_rank != int(float(saved_row["first_gold_note_rank"])):
                raise ValueError(
                    f"rank reproduction mismatch for {case.case_id}/{query_id}: "
                    f"{first_rank} != {saved_row['first_gold_note_rank']}"
                )
            gold_documents = [documents[note_id] for note_id in gold]
            query_terms = filter_tokens(query.question)
            body_terms = set().union(*(
                filter_tokens(document.body_text) for document in gold_documents
            ))
            tag_terms = set().union(*(
                filter_tokens(" ".join(document.tag_paths).replace("/", " "))
                for document in gold_documents
            ))
            lexical_overlap = len(query_terms & (body_terms | tag_terms)) / max(1, len(query_terms))
            minimum_gold_tokens = min(token_counts[note_id] for note_id in gold)
            failure = classify_failure(
                first_rank=first_rank,
                recovered_at_4096=saved_row["hit_tokens_4096"] == "True",
                minimum_gold_tokens=minimum_gold_tokens,
            )
            baseline = indexed[(case.case_id, query_id, BASELINE)]
            baseline_rank = int(float(baseline["first_gold_note_rank"]))
            graph_delta = baseline_rank - first_rank
            output.append({
                "case_id": case.case_id,
                "query_id": query_id,
                "question_type": query.question_type,
                "question": query.question,
                "gold_notes": len(gold),
                "gold_sessions": len({note_case.note_sessions[note] for note in gold}),
                "outcome": failure.outcome,
                "rank_band": failure.rank_band,
                "first_gold_rank": first_rank,
                "recovered_at_4096": saved_row["hit_tokens_4096"] == "True",
                "minimum_gold_tokens": minimum_gold_tokens,
                "maximum_gold_tokens": max(token_counts[note_id] for note_id in gold),
                "query_gold_lexical_overlap": lexical_overlap,
                "zero_lexical_overlap": lexical_overlap == 0.0,
                "temporal_query": bool(query_terms & TEMPORAL_TERMS),
                "question_only_gold": all(
                    answer_bearing_score(document.body_text) == 0.0
                    for document in gold_documents
                ),
                "semantic_first_gold_rank": _rank(semantic, gold),
                "deterministic_first_gold_rank": _rank(deterministic, gold),
                "graph_first_gold_rank": _rank(localized, gold),
                "experiment5_first_gold_rank": baseline_rank,
                "experiment6_first_gold_rank": first_rank,
                "graph_rank_improvement": graph_delta,
                "graph_positive_on_gold": _best_score(localized, gold) > 0.0,
                "best_gold_semantic_score": _best_score(semantic, gold),
                "best_gold_deterministic_score": _best_score(deterministic, gold),
                "best_gold_graph_score": _best_score(localized, gold),
                "gold_note_ids": saved_row["gold_note_ids"],
            })
    metadata = {
        "queries": len(selected_rows),
        "misses": len(misses),
        "coverage": 1 - len(misses) / len(selected_rows),
        "question_type_totals": dict(sorted(Counter(
            row["question_type"] for row in selected_rows.values()
        ).items())),
        "dataset_sha256": _sha256(paths.dataset),
        "manifest_identity": _manifest_identity(loaded.case_dirs.values()),
        "model": model,
        "model_parameter_count": ranker.parameter_count,
        "model_revision": _cached_model_revision(model, model_cache),
    }
    return sorted(output, key=lambda row: (row["case_id"], row["query_id"])), metadata


def summarize(rows: Sequence[Mapping[str, Any]], metadata: Mapping[str, Any]) -> list[dict[str, Any]]:
    categories = Counter(str(row["outcome"]) for row in rows)
    ranks = Counter(str(row["rank_band"]) for row in rows)
    summary = [
        {"section": "overall", "category": "evaluable_queries", "count": metadata["queries"], "fraction_of_misses": None},
        {"section": "overall", "category": "misses_at_2048", "count": metadata["misses"], "fraction_of_misses": 1.0},
    ]
    for category, count in sorted(categories.items()):
        summary.append({"section": "outcome", "category": category, "count": count, "fraction_of_misses": count / len(rows)})
    for category, count in sorted(ranks.items()):
        summary.append({"section": "rank_band", "category": category, "count": count, "fraction_of_misses": count / len(rows)})
    flags = {
        "multiple_gold_notes": lambda row: int(row["gold_notes"]) > 1,
        "multiple_gold_sessions": lambda row: int(row["gold_sessions"]) > 1,
        "zero_lexical_overlap": lambda row: bool(row["zero_lexical_overlap"]),
        "temporal_query": lambda row: bool(row["temporal_query"]),
        "question_only_gold": lambda row: bool(row["question_only_gold"]),
        "semantic_gold_below_20": lambda row: int(row["semantic_first_gold_rank"]) > 20,
        "deterministic_gold_below_20": lambda row: int(row["deterministic_first_gold_rank"]) > 20,
        "graph_gold_below_20": lambda row: int(row["graph_first_gold_rank"]) > 20,
        "graph_improved_rank": lambda row: int(row["graph_rank_improvement"]) > 0,
        "graph_worsened_rank": lambda row: int(row["graph_rank_improvement"]) < 0,
        "graph_positive_on_gold": lambda row: bool(row["graph_positive_on_gold"]),
    }
    for category, predicate in flags.items():
        count = sum(predicate(row) for row in rows)
        summary.append({"section": "diagnostic", "category": category, "count": count, "fraction_of_misses": count / len(rows)})
    return summary


def question_type_summary(
    rows: Sequence[Mapping[str, Any]], metadata: Mapping[str, Any]
) -> list[dict[str, Any]]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["question_type"])].append(row)
    return [{
        "question_type": question_type,
        "evaluable_queries": int(metadata["question_type_totals"][question_type]),
        "misses": len(group),
        "miss_rate": len(group) / int(metadata["question_type_totals"][question_type]),
        "fraction_of_misses": len(group) / len(rows),
        "mean_first_gold_rank": _mean(int(row["first_gold_rank"]) for row in group),
        "recovered_at_4096": sum(bool(row["recovered_at_4096"]) for row in group),
        "zero_lexical_overlap": sum(bool(row["zero_lexical_overlap"]) for row in group),
    } for question_type, group in sorted(grouped.items())]


def _percent(value: float) -> str:
    return f"{100 * value:.2f}%"


def _write_report(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
    metadata: Mapping[str, Any],
    types: Sequence[Mapping[str, Any]],
) -> None:
    outcomes = Counter(str(row["outcome"]) for row in rows)
    ranks = Counter(str(row["rank_band"]) for row in rows)
    flags = {
        "Multiple gold notes": sum(int(row["gold_notes"]) > 1 for row in rows),
        "Multiple gold sessions": sum(int(row["gold_sessions"]) > 1 for row in rows),
        "Zero query/gold lexical overlap": sum(bool(row["zero_lexical_overlap"]) for row in rows),
        "Temporal query": sum(bool(row["temporal_query"]) for row in rows),
        "Question-only gold note": sum(bool(row["question_only_gold"]) for row in rows),
        "Graph positive on a gold note": sum(bool(row["graph_positive_on_gold"]) for row in rows),
        "Graph improved final first-gold rank": sum(int(row["graph_rank_improvement"]) > 0 for row in rows),
        "Graph worsened final first-gold rank": sum(int(row["graph_rank_improvement"]) < 0 for row in rows),
    }
    lines = [
        "# Experiment 10 artifact summary: LoCoMo failure analysis",
        "",
        f"The selected Experiment 7 pipeline retrieves at least one exact-source gold note within 2,048 proxy tokens for {_percent(float(metadata['coverage']))} of the {metadata['queries']} held-out evaluable LoCoMo queries. This analysis covers the remaining {metadata['misses']} misses.",
        "",
        "| Outcome | Misses | Share of misses |",
        "| --- | ---: | ---: |",
        f"| Recovered at 4,096 tokens | {outcomes['recovered_by_4096']} | {_percent(outcomes['recovered_by_4096'] / len(rows))} |",
        f"| Still below the 4,096-token context | {outcomes['ranked_below_4096_context']} | {_percent(outcomes['ranked_below_4096_context'] / len(rows))} |",
        f"| Gold note alone exceeds 2,048 tokens | {outcomes['gold_note_exceeds_budget']} | {_percent(outcomes['gold_note_exceeds_budget'] / len(rows))} |",
        "",
        "| First gold-note rank | Misses | Share |",
        "| --- | ---: | ---: |",
    ]
    for band in ("1-20", "21-50", "51-100", "101+"):
        lines.append(f"| {band} | {ranks[band]} | {_percent(ranks[band] / len(rows))} |")
    lines.extend([
        "",
        "| Question type | Evaluable queries | Misses | Miss rate | Mean first-gold rank among misses |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for row in types:
        lines.append(
            f"| {row['question_type']} | {row['evaluable_queries']} | {row['misses']} | "
            f"{_percent(float(row['miss_rate']))} | {float(row['mean_first_gold_rank']):.1f} |"
        )
    lines.extend([
        "",
        "| Diagnostic among the misses | Count | Share |",
        "| --- | ---: | ---: |",
    ])
    for label, count in flags.items():
        lines.append(f"| {label} | {count} | {_percent(count / len(rows))} |")
    lines.extend([
        "",
        "All analyzed queries have annotated gold notes in the indexed corpus and use the all-notes candidate condition. The runner also reproduces each saved Experiment 7 first-gold rank exactly before assigning a cause. These residual failures therefore measure ordering and context packing rather than candidate filtering or missing ingestion output.",
        "",
        "See `per_miss.csv` for the query text, exact gold IDs, component ranks, graph contribution, lexical overlap, temporal flag, and token sizes for every miss.",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--corpus-version", default=DEFAULT_CORPUS_VERSION)
    parser.add_argument("--corpus-root", type=Path)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--model", default=DEFAULT_EMBEDDING_MODELS[0])
    parser.add_argument("--model-cache", type=Path, default=DEFAULT_MODEL_CACHE)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    rows, metadata = analyze(
        results_path=args.results,
        corpus_version=args.corpus_version,
        corpus_root=args.corpus_root,
        model=args.model,
        model_cache=args.model_cache,
        device=args.device,
    )
    summaries = summarize(rows, metadata)
    types = question_type_summary(rows, metadata)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(args.output_dir / "per_miss.csv", rows)
    _write_csv(args.output_dir / "summary.csv", summaries)
    _write_csv(args.output_dir / "question_types.csv", types)
    _write_report(args.output_dir / "summary.md", rows, metadata, types)
    run = {
        "experiment": "failure_analysis",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_head": _git_head(),
        "corpus_version": args.corpus_version,
        "source_results": str(args.results.resolve()),
        "selected_condition": SELECTED,
        **metadata,
    }
    (args.output_dir / "run.json").write_text(
        json.dumps(run, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"analyzed {len(rows)} misses")
    print(f"wrote {args.output_dir}")


if __name__ == "__main__":
    main()
