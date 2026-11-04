"""Test a soft tag-first prior after body-or-tag session filtering.

Usage: python -m src.evaluations.evaluate_tag_prior --help
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any

from src.evaluations.evaluate_session_filter import (
    _corpus_caveat,
    _git_head,
    _sha256_file,
    _split,
)
from src.evaluations.tag_graph.retrieval.filtering.longmemeval_v6 import (
    HISTORICAL_LONGMEMEVAL_NOTE_IDENTITY,
    cases_with_skipped_user_messages,
    load_longmemeval_session_features,
    validate_evaluation_manifest,
)
from src.methods.tag_graph.retrieval.filtering import SessionFilter
from src.methods.tag_graph.retrieval.ranking import SessionRanker


def evaluate(
    *,
    records: list[dict[str, Any]],
    corpus_root: Path,
    bonuses: tuple[float, ...] = (0.0, 0.05, 0.1, 0.2, 0.4, 0.8, 1.2),
    cutoffs: tuple[int, ...] = (1, 3, 5, 10),
    seed: str = "longmemeval-v6-filter-v1",
    test_fraction: float = 0.2,
    expected_model: str | None = None,
    expected_note_identity_version: str | None = None,
) -> dict[str, Any]:
    """Sweep tag bonuses; select only from development all-gold@5."""
    if not bonuses or any(not math.isfinite(value) or value < 0 for value in bonuses):
        raise ValueError("bonuses must be finite and nonnegative")
    if not cutoffs or any(k < 1 for k in cutoffs) or 5 not in cutoffs:
        raise ValueError("cutoffs must be positive and include 5")
    bonuses = tuple(sorted(set(bonuses)))
    cutoffs = tuple(sorted(set(cutoffs)))
    legacy_exclusions = set(cases_with_skipped_user_messages(records))
    excluded: set[str] = set()
    corpus_identity = None
    failures: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []

    for record in records:
        case_id = str(record["question_id"])
        known_note_identity = (
            corpus_identity.note_identity_version
            if corpus_identity is not None
            else expected_note_identity_version
        )
        if (
            known_note_identity == HISTORICAL_LONGMEMEVAL_NOTE_IDENTITY
            and case_id in legacy_exclusions
        ):
            excluded.add(case_id)
            continue
        case_dir = corpus_root / case_id
        if not case_dir.is_dir():
            failures.append({"case_id": case_id, "reason": "case directory absent"})
            continue
        manifest = json.loads((case_dir / "ingestion_manifest.json").read_text(encoding="utf-8"))
        corpus_identity = validate_evaluation_manifest(
            manifest,
            case_id=case_id,
            expected_model=expected_model,
            expected_note_identity_version=expected_note_identity_version,
            observed_identity=corpus_identity,
        )
        if (
            corpus_identity.note_identity_version
            == HISTORICAL_LONGMEMEVAL_NOTE_IDENTITY
            and case_id in legacy_exclusions
        ):
            excluded.add(case_id)
            continue

        sessions = load_longmemeval_session_features(
            record,
            case_dir,
            note_identity_version=corpus_identity.note_identity_version,
        )
        indexed = {session.session_id for session in sessions}
        gold = frozenset(str(item) for item in record.get("answer_session_ids") or [])
        if not gold or gold - indexed:
            failures.append({
                "case_id": case_id,
                "reason": "no gold session IDs" if not gold else "gold session has no note",
                "missing_gold_session_ids": sorted(gold - indexed),
            })
            continue

        query = str(record["question"])
        split = _split(case_id, seed=seed, test_fraction=test_fraction)
        session_filter = SessionFilter(sessions)
        body = session_filter.filter(query, mode="lexical")
        tags = session_filter.filter(query, mode="tags")
        candidates = body | tags
        ranker = SessionRanker(sessions)
        base_scores = ranker.score_all(query)
        for bonus in bonuses:
            ranked = ranker.rank_with_tag_bonus(
                base_scores, candidates, tags, bonus=bonus,
            )
            first_gold_rank = next(
                (position for position, session_id in enumerate(ranked, start=1)
                 if session_id in gold),
                None,
            )
            for k in cutoffs:
                top = frozenset(ranked[:k])
                rows.append({
                    "case_id": case_id,
                    "question_type": str(record.get("question_type") or "unknown"),
                    "split": split,
                    "bonus": bonus,
                    "k": k,
                    "total_sessions": len(sessions),
                    "candidate_count": len(candidates),
                    "body_only_count": len(body - tags),
                    "tag_only_count": len(tags - body),
                    "both_count": len(body & tags),
                    "gold_session_count": len(gold),
                    "candidate_all_gold": gold <= candidates,
                    "candidate_any_gold": bool(gold & candidates),
                    "topk_all_gold": gold <= top,
                    "topk_any_gold": bool(gold & top),
                    "topk_gold_recall": len(gold & top) / len(gold),
                    "first_gold_rank": first_gold_rank,
                    "reciprocal_rank_at_k": (
                        1 / first_gold_rank
                        if first_gold_rank is not None and first_gold_rank <= k else 0.0
                    ),
                    "reciprocal_rank_full": (
                        1 / first_gold_rank if first_gold_rank is not None else 0.0
                    ),
                    "gold_session_ids": sorted(gold),
                    "topk_session_ids": list(ranked[:k]),
                    "missing_gold_session_ids": sorted(gold - top),
                })

    grouped: dict[tuple[float, int, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["bonus"], row["k"], row["split"])].append(row)
    summary = [
        {
            "bonus": bonus,
            "k": k,
            "split": split,
            "queries": len(group),
            "all_gold_at_k": sum(row["topk_all_gold"] for row in group) / len(group),
            "any_gold_at_k": sum(row["topk_any_gold"] for row in group) / len(group),
            "mean_gold_recall_at_k": mean(row["topk_gold_recall"] for row in group),
            "mrr_at_k": mean(row["reciprocal_rank_at_k"] for row in group),
            "mrr_full_candidates": mean(row["reciprocal_rank_full"] for row in group),
            "candidate_all_gold": sum(row["candidate_all_gold"] for row in group) / len(group),
            "candidate_any_gold": sum(row["candidate_any_gold"] for row in group) / len(group),
            "mean_candidates": mean(row["candidate_count"] for row in group),
            "mean_tag_only": mean(row["tag_only_count"] for row in group),
            "mean_body_only": mean(row["body_only_count"] for row in group),
            "mean_both": mean(row["both_count"] for row in group),
        }
        for (bonus, k, split), group in sorted(grouped.items())
    ]
    dev_at_five = [row for row in summary if row["split"] == "development" and row["k"] == 5]
    selected = max(
        dev_at_five,
        key=lambda row: (
            row["all_gold_at_k"], row["mean_gold_recall_at_k"],
            row["any_gold_at_k"], -row["bonus"],
        ),
    )
    return {
        "rows": rows,
        "summary": summary,
        "selected_bonus": selected["bonus"],
        "excluded_case_ids": sorted(excluded),
        "source_failures": failures,
        "cases_in_source": len(records),
        "bonuses": bonuses,
        "cutoffs": cutoffs,
        "corpus_identity": (
            corpus_identity.as_dict() if corpus_identity is not None else None
        ),
    }


def _write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: "|".join(value) if isinstance(value, list) else value
                for key, value in row.items()
            })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--corpus-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bonuses", type=float, nargs="+", default=(0.0, 0.05, 0.1, 0.2, 0.4, 0.8, 1.2))
    parser.add_argument("--cutoffs", type=int, nargs="+", default=(1, 3, 5, 10))
    parser.add_argument("--seed", default="longmemeval-v6-filter-v1")
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--model")
    parser.add_argument("--note-identity-version")
    args = parser.parse_args()
    if not 0 < args.test_fraction < 1:
        parser.error("--test-fraction must be in (0, 1)")

    records = json.loads(args.dataset.read_text(encoding="utf-8"))
    result = evaluate(
        records=records,
        corpus_root=args.corpus_root,
        bonuses=tuple(args.bonuses),
        cutoffs=tuple(args.cutoffs),
        seed=args.seed,
        test_fraction=args.test_fraction,
        expected_model=args.model,
        expected_note_identity_version=args.note_identity_version,
    )
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    _write_csv(output / "summary.csv", result["summary"], [
        "bonus", "k", "split", "queries", "all_gold_at_k", "any_gold_at_k",
        "mean_gold_recall_at_k", "mrr_at_k", "mrr_full_candidates",
        "candidate_all_gold", "candidate_any_gold",
        "mean_candidates", "mean_tag_only", "mean_body_only", "mean_both",
    ])
    _write_csv(output / "per_query.csv", result["rows"], [
        "case_id", "question_type", "split", "bonus", "k", "total_sessions",
        "candidate_count", "body_only_count", "tag_only_count", "both_count",
        "gold_session_count", "candidate_all_gold", "candidate_any_gold",
        "topk_all_gold", "topk_any_gold", "topk_gold_recall", "first_gold_rank",
        "reciprocal_rank_at_k", "reciprocal_rank_full",
        "gold_session_ids", "topk_session_ids", "missing_gold_session_ids",
    ])
    metadata = {
        "status": "preliminary",
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "caveat": _corpus_caveat(result["corpus_identity"]),
        "dataset": str(args.dataset.resolve()),
        "dataset_sha256": _sha256_file(args.dataset),
        "corpus_root": str(args.corpus_root.resolve()),
        "corpus_git_commit": _git_head(args.corpus_root),
        "code_file_sha256": {
            name: _sha256_file(path)
            for name, path in {
                "ranking": Path(__file__).resolve().parents[1] / "methods/tag_graph/retrieval/ranking.py",
                "filtering": Path(__file__).resolve().parents[1] / "methods/tag_graph/retrieval/filtering.py",
                "token_comparison": Path(__file__).resolve().parents[1] / "methods/tag_graph/token_comparison.py",
                "v6_session_index": Path(__file__).resolve().parent / "retrieval/filtering/longmemeval_v6.py",
                "evaluation": Path(__file__).resolve(),
            }.items()
        },
        "scorer": "full-index session body-plus-tag IDF, divided by full-index maximum, plus bonus for tag-filter provenance",
        "filter": "body-or-tag union with morphological matching, min_overlap=1",
        "mrr_definition": "mean reciprocal rank of first annotated gold session; reciprocal rank is zero when absent from the candidate list or beyond cutoff",
        "selection_rule": "maximize development all-gold@5, then mean gold recall@5, then any-gold@5, then smaller bonus",
        "selected_bonus": result["selected_bonus"],
        "bonuses": list(result["bonuses"]),
        "cutoffs": list(result["cutoffs"]),
        "test_fraction": args.test_fraction,
        "split_seed": args.seed,
        "corpus_identity": result["corpus_identity"],
        "cases_in_source": result["cases_in_source"],
        "excluded_case_ids": result["excluded_case_ids"],
        "source_failures": result["source_failures"],
        "summary": result["summary"],
    }
    (output / "summary.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "selected_bonus": result["selected_bonus"],
        "excluded_cases": len(result["excluded_case_ids"]),
        "source_failures": len(result["source_failures"]),
        "top_five": [row for row in result["summary"] if row["k"] == 5],
        "output_dir": str(output),
    }, indent=2))


if __name__ == "__main__":
    main()
