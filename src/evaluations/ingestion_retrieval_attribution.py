"""Attribute LoCoMo retrieval misses to ingestion, retrieval, or benchmark data.

This analysis consumes top-40 tag-only results plus optional top-5 hybrid
(tag + preserved note body) results.  It does not mutate an ingestion corpus.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.benchmarks.locomo import LocomoAdapter
from src.benchmarks.locomo_rendering import LocomoInteractionRenderer
from src.benchmarks.ingestion_profiles import render_interaction_messages
from src.evaluations.ingestion_quality import GENERIC_TAG_TOKENS
from src.methods.tag_graph.ingestion.formatting import build_stored_note_text
from src.methods.tag_graph.retrieval.corpus_stats import tokenize_tag
from src.methods.tag_graph.util import query_tokens


def _pct(numerator: int | float, denominator: int | float) -> float:
    return 0.0 if not denominator else 100.0 * numerator / denominator


def _load_rows(path: Path) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return {row["question_id"]: row for row in csv.DictReader(handle)}


def _load_tag_tokens(
    path: Path,
    *,
    model: str,
) -> dict[tuple[str, str], frozenset[str]]:
    result = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["model"] != model:
                continue
            tokens: set[str] = set()
            for tag in filter(None, row["tags"].split("|")):
                tokens.update(tokenize_tag(tag))
            result[(row["case_id"], row["source_id"])] = frozenset(
                tokens - GENERIC_TAG_TOKENS
            )
    return result


def _retrieved_ids(row: Mapping[str, str] | None, *, depth: int) -> list[str]:
    if row is None:
        return []
    return [
        value
        for rank in range(1, depth + 1)
        if (value := row.get(f"session_{rank}", ""))
    ]


def _rank(ids: Sequence[str], relevant: set[str]) -> int | None:
    return next(
        (rank for rank, source_id in enumerate(ids, start=1) if source_id in relevant),
        None,
    )


def _metric_summary(
    rows: Sequence[Mapping[str, Any]],
    *,
    rank_key: str = "tag_rank",
    depths: Sequence[int] = (1, 3, 5, 10, 20, 40),
) -> dict[str, Any]:
    result: dict[str, Any] = {"questions": len(rows)}
    for depth in depths:
        available = [row for row in rows if row.get(rank_key) is not None]
        hits = sum(int(row[rank_key] <= depth) for row in available)
        result[f"hit_at_{depth}"] = hits
        result[f"hit_at_{depth}_pct"] = _pct(hits, len(rows))
    reciprocal_ranks = [
        1.0 / row[rank_key] if row.get(rank_key) else 0.0
        for row in rows
    ]
    result[f"mrr_at_{max(depths)}"] = (
        sum(reciprocal_ranks) / len(reciprocal_ranks) if reciprocal_ranks else 0.0
    )
    recall_key = "hybrid_recall_at_5" if rank_key == "hybrid_rank" else "tag_recall_at_5"
    complete_key = (
        "hybrid_complete_at_5" if rank_key == "hybrid_rank" else "tag_complete_at_5"
    )
    if rows and recall_key in rows[0]:
        result["mean_evidence_recall_at_5"] = sum(
            float(row[recall_key]) for row in rows
        ) / len(rows)
        result["complete_evidence_at_5"] = sum(
            int(row[complete_key]) for row in rows
        )
        result["complete_evidence_at_5_pct"] = _pct(
            result["complete_evidence_at_5"], len(rows)
        )
    return result


def attribute_model(
    *,
    dataset_path: Path,
    turns_csv: Path,
    model: str,
    tag_csv: Path,
    hybrid_csv: Path | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    adapter = LocomoAdapter()
    queries = tuple(adapter.load_queries(dataset_path))
    cases = {case.case_id: case for case in adapter.load_cases(dataset_path)}
    known_sources = {
        case_id: {interaction.source_id for interaction in case.interactions}
        for case_id, case in cases.items()
    }
    participant_tokens_by_case = {
        case_id: {
            token
            for interaction in case.interactions
            for token in query_tokens(str(interaction.metadata.get("speaker", "")))
        }
        for case_id, case in cases.items()
    }
    renderer = LocomoInteractionRenderer(mode="speaker_caption")

    def _stored_note_text(interaction):
        messages, metadata = render_interaction_messages(interaction, renderer)
        return build_stored_note_text(messages, metadata)

    source_body_tokens = {
        (case_id, interaction.source_id): query_tokens(
            _stored_note_text(interaction)
        )
        for case_id, case in cases.items()
        for interaction in case.interactions
    }
    tag_rows = _load_rows(tag_csv)
    hybrid_rows = _load_rows(hybrid_csv) if hybrid_csv and hybrid_csv.exists() else {}
    note_tag_tokens = _load_tag_tokens(turns_csv, model=model)

    output_rows = []
    labels: Counter[str] = Counter()
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    positive_questions = 0
    benchmark_unscorable = 0

    for query in queries:
        evidence = set(query.relevance.evidence_ids)
        if query.question_type == "5" or not evidence:
            continue
        positive_questions += 1
        missing_from_benchmark = sorted(evidence - known_sources[query.case_id])
        retrievable_evidence = evidence & known_sources[query.case_id]
        tag_ids = _retrieved_ids(tag_rows.get(query.query_id), depth=40)
        hybrid_ids = _retrieved_ids(hybrid_rows.get(query.query_id), depth=5)
        tag_rank = _rank(tag_ids, retrievable_evidence)
        hybrid_rank = _rank(hybrid_ids, retrievable_evidence)
        tag_found_at_5 = retrievable_evidence & set(tag_ids[:5])
        hybrid_found_at_5 = retrievable_evidence & set(hybrid_ids[:5])
        evidence_count = len(retrievable_evidence)

        participant_tokens = participant_tokens_by_case[query.case_id]
        question_terms = (
            query_tokens(query.question) - GENERIC_TAG_TOKENS - participant_tokens
        )
        answer_terms = query_tokens(str(query.gold_answer)) - GENERIC_TAG_TOKENS
        evidence_tokens = [
            note_tag_tokens.get((query.case_id, source_id), frozenset())
            for source_id in retrievable_evidence
        ]
        question_signal = any(
            (tokens - participant_tokens) & question_terms
            for tokens in evidence_tokens
        )
        answer_signal = any(tokens & answer_terms for tokens in evidence_tokens)
        evidence_body_tokens = [
            source_body_tokens.get((query.case_id, source_id), set())
            for source_id in retrievable_evidence
        ]
        body_question_signal = any(
            (tokens - participant_tokens) & question_terms
            for tokens in evidence_body_tokens
        )
        body_answer_signal = any(tokens & answer_terms for tokens in evidence_body_tokens)

        if not retrievable_evidence:
            label = "benchmark_evidence_unresolvable"
            benchmark_unscorable += 1
        elif tag_rank is not None and tag_rank <= 5:
            label = "success_tag_top5"
        elif tag_rank is not None:
            label = "retrieval_ranking_failure"
        elif hybrid_rank is not None:
            label = "ingestion_tag_signal_failure_body_rescues"
        elif question_signal:
            label = "retrieval_scoring_or_candidate_failure"
        elif answer_signal:
            label = "query_tag_vocabulary_mismatch"
        elif body_question_signal or body_answer_signal:
            label = "ingestion_tag_signal_failure_likely"
        else:
            label = "benchmark_context_or_lexical_unassessable"

        labels[label] += 1
        row = {
            "model": model,
            "question_id": query.query_id,
            "case_id": query.case_id,
            "question_type": query.question_type,
            "question": query.question,
            "gold_answer": str(query.gold_answer),
            "evidence_ids": "|".join(sorted(evidence)),
            "missing_benchmark_evidence": "|".join(missing_from_benchmark),
            "retrievable_evidence_count": evidence_count,
            "tag_rank": tag_rank,
            "tag_recall_at_5": len(tag_found_at_5) / evidence_count if evidence_count else 0.0,
            "tag_complete_at_5": bool(evidence_count) and tag_found_at_5 == retrievable_evidence,
            "hybrid_rank": hybrid_rank,
            "hybrid_recall_at_5": (
                len(hybrid_found_at_5) / evidence_count if evidence_count else 0.0
            ),
            "hybrid_complete_at_5": (
                bool(evidence_count) and hybrid_found_at_5 == retrievable_evidence
            ),
            "gold_tag_question_signal": question_signal,
            "gold_tag_answer_signal": answer_signal,
            "gold_body_question_signal": body_question_signal,
            "gold_body_answer_signal": body_answer_signal,
            "attribution": label,
        }
        output_rows.append(row)
        if retrievable_evidence:
            by_category[query.question_type].append(row)

    scorable = [
        row for row in output_rows
        if row["attribution"] != "benchmark_evidence_unresolvable"
    ]
    top5_misses = [row for row in scorable if not row["tag_rank"] or row["tag_rank"] > 5]
    miss_labels = Counter(row["attribution"] for row in top5_misses)
    summary = {
        "model": model,
        "positive_questions_with_evidence": positive_questions,
        "benchmark_unscorable_questions": benchmark_unscorable,
        "scorable_questions": len(scorable),
        "tag_only": _metric_summary(scorable),
        "hybrid_available": bool(hybrid_rows),
        "top5_misses": len(top5_misses),
        "attribution_all": dict(sorted(labels.items())),
        "attribution_among_top5_misses": dict(sorted(miss_labels.items())),
        "attribution_among_top5_misses_pct": {
            key: _pct(value, len(top5_misses))
            for key, value in sorted(miss_labels.items())
        },
        "by_question_type": {
            category: {
                "tag_only": _metric_summary(rows),
                **(
                    {
                        "hybrid": _metric_summary(
                            rows,
                            rank_key="hybrid_rank",
                            depths=(1, 3, 5),
                        )
                    }
                    if hybrid_rows
                    else {}
                ),
            }
            for category, rows in sorted(by_category.items())
        },
    }
    if hybrid_rows:
        summary["hybrid"] = _metric_summary(
            scorable,
            rank_key="hybrid_rank",
            depths=(1, 3, 5),
        )
        hybrid_hits = sum(
            int(row["hybrid_rank"] is not None and row["hybrid_rank"] <= 5)
            for row in scorable
        )
        summary["hybrid_hit_at_5"] = hybrid_hits
        summary["hybrid_hit_at_5_pct"] = _pct(hybrid_hits, len(scorable))
        tag_misses = [row for row in scorable if not row["tag_rank"] or row["tag_rank"] > 5]
        rescued = sum(int(row["hybrid_rank"] is not None) for row in tag_misses)
        summary["tag_top5_misses_rescued_by_hybrid"] = rescued
        summary["tag_top5_miss_rescue_rate_pct"] = _pct(rescued, len(tag_misses))
    return summary, output_rows


def write_outputs(
    *,
    summary_path: Path,
    rows_path: Path,
    summary: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
) -> None:
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    rows_path.parent.mkdir(parents=True, exist_ok=True)
    fields = tuple(rows[0]) if rows else ()
    with rows_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--turns-csv", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--tag-csv", type=Path, required=True)
    parser.add_argument("--hybrid-csv", type=Path)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    summary, rows = attribute_model(
        dataset_path=args.dataset,
        turns_csv=args.turns_csv,
        model=args.model,
        tag_csv=args.tag_csv,
        hybrid_csv=args.hybrid_csv,
    )
    write_outputs(
        summary_path=args.output_json,
        rows_path=args.output_csv,
        summary=summary,
        rows=rows,
    )
    print(f"Wrote attribution for {len(rows)} positive questions")


if __name__ == "__main__":
    main()
