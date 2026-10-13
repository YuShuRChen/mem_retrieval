"""Compare one fixed session ranker after each LongMemEval v6 filter.

Usage: python -m src.evaluations.evaluate_session_ranking --help
"""

from __future__ import annotations

import argparse
import csv
import json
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
from src.methods.tag_graph.retrieval.filtering import SessionFilter, TokenNormalization
from src.methods.tag_graph.retrieval.ranking import SessionRanker


def _filter_settings(parent_hops: tuple[int, ...]) -> tuple[tuple[str, str, int], ...]:
    settings = [("all", "all", 0), ("lexical", "lexical", 0)]
    for mode in ("tags", "union"):
        settings.extend(
            (mode if hops == 0 else f"{mode}_parent{hops}", mode, hops)
            for hops in parent_hops
        )
    return tuple(settings)


def evaluate(
    *,
    records: list[dict[str, Any]],
    corpus_root: Path,
    normalization: TokenNormalization = "morphological",
    seed: str = "longmemeval-v6-filter-v1",
    test_fraction: float = 0.2,
    cutoffs: tuple[int, ...] = (1, 3, 5, 10),
    parent_hops: tuple[int, ...] = (0,),
    expected_model: str | None = None,
    expected_note_identity_version: str | None = None,
) -> dict[str, Any]:
    """Rank after each filter with scores fixed across candidate subsets."""
    if not cutoffs or any(k < 1 for k in cutoffs):
        raise ValueError("cutoffs must be positive")
    if not parent_hops or any(hops not in (0, 1, 2) for hops in parent_hops):
        raise ValueError("parent_hops must contain only 0, 1, or 2")
    parent_hops = tuple(sorted(set(parent_hops)))
    legacy_exclusions = set(cases_with_skipped_user_messages(records))
    excluded: set[str] = set()
    corpus_identity = None
    source_failures: list[dict[str, Any]] = []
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
            source_failures.append({"case_id": case_id, "reason": "case directory absent"})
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
            source_failures.append({
                "case_id": case_id,
                "reason": "no gold session IDs" if not gold else "gold session has no note",
                "missing_gold_session_ids": sorted(gold - indexed),
            })
            continue

        query = str(record["question"])
        split = _split(case_id, seed=seed, test_fraction=test_fraction)
        session_filter = SessionFilter(sessions, normalization=normalization)
        ranker = SessionRanker(sessions, normalization=normalization)
        scores = ranker.score_all(query)
        for label, mode, hops in _filter_settings(parent_hops):
            candidates = session_filter.filter(
                query, mode=mode, min_overlap=1, parent_hops=hops,
            )
            ranked = ranker.rank(scores, candidates)
            for k in cutoffs:
                top = frozenset(ranked[:k])
                rows.append({
                    "case_id": case_id,
                    "question_type": str(record.get("question_type") or "unknown"),
                    "split": split,
                    "mode": label,
                    "parent_hops": hops,
                    "k": k,
                    "total_sessions": len(sessions),
                    "candidate_count": len(candidates),
                    "gold_session_count": len(gold),
                    "candidate_all_gold": gold <= candidates,
                    "candidate_any_gold": bool(gold & candidates),
                    "topk_all_gold": gold <= top,
                    "topk_any_gold": bool(gold & top),
                    "topk_gold_recall": len(gold & top) / len(gold),
                    "gold_session_ids": sorted(gold),
                    "topk_session_ids": list(ranked[:k]),
                    "missing_gold_session_ids": sorted(gold - top),
                })

    grouped: dict[tuple[str, int, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["mode"], row["k"], row["split"])].append(row)
    summary = [
        {
            "mode": mode,
            "parent_hops": group[0]["parent_hops"],
            "k": k,
            "split": split,
            "queries": len(group),
            "all_gold_at_k": sum(row["topk_all_gold"] for row in group) / len(group),
            "any_gold_at_k": sum(row["topk_any_gold"] for row in group) / len(group),
            "mean_gold_recall_at_k": mean(row["topk_gold_recall"] for row in group),
            "candidate_all_gold": sum(row["candidate_all_gold"] for row in group) / len(group),
            "candidate_any_gold": sum(row["candidate_any_gold"] for row in group) / len(group),
            "mean_candidates": mean(row["candidate_count"] for row in group),
        }
        for (mode, k, split), group in sorted(grouped.items())
    ]
    return {
        "rows": rows,
        "summary": summary,
        "excluded_case_ids": sorted(excluded),
        "source_failures": source_failures,
        "cases_in_source": len(records),
        "normalization": normalization,
        "cutoffs": cutoffs,
        "parent_hops": parent_hops,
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
    parser.add_argument("--normalization", choices=("exact", "morphological"), default="morphological")
    parser.add_argument("--seed", default="longmemeval-v6-filter-v1")
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--cutoffs", type=int, nargs="+", default=(1, 3, 5, 10))
    parser.add_argument("--parent-hops", type=int, nargs="+", default=(0,))
    parser.add_argument("--model")
    parser.add_argument("--note-identity-version")
    args = parser.parse_args()
    if not 0 < args.test_fraction < 1:
        parser.error("--test-fraction must be in (0, 1)")
    if any(k < 1 for k in args.cutoffs):
        parser.error("--cutoffs must be positive")
    if any(hops not in (0, 1, 2) for hops in args.parent_hops):
        parser.error("--parent-hops must contain only 0, 1, or 2")

    records = json.loads(args.dataset.read_text(encoding="utf-8"))
    result = evaluate(
        records=records,
        corpus_root=args.corpus_root,
        normalization=args.normalization,
        seed=args.seed,
        test_fraction=args.test_fraction,
        cutoffs=tuple(sorted(set(args.cutoffs))),
        parent_hops=tuple(sorted(set(args.parent_hops))),
        expected_model=args.model,
        expected_note_identity_version=args.note_identity_version,
    )
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    _write_csv(output / "summary.csv", result["summary"], [
        "mode", "parent_hops", "k", "split", "queries", "all_gold_at_k", "any_gold_at_k",
        "mean_gold_recall_at_k", "candidate_all_gold", "candidate_any_gold",
        "mean_candidates",
    ])
    _write_csv(output / "per_query.csv", result["rows"], [
        "case_id", "question_type", "split", "mode", "parent_hops", "k", "total_sessions",
        "candidate_count", "gold_session_count", "candidate_all_gold",
        "candidate_any_gold", "topk_all_gold", "topk_any_gold",
        "topk_gold_recall", "gold_session_ids", "topk_session_ids",
        "missing_gold_session_ids",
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
        "scorer": "session-level body and tag token IDF overlap, equal channel weights; full indexed-case statistics",
        "filter_min_overlap": 1,
        "normalization": result["normalization"],
        "cutoffs": list(result["cutoffs"]),
        "parent_hops": list(result["parent_hops"]),
        "corpus_identity": result["corpus_identity"],
        "test_fraction": args.test_fraction,
        "split_seed": args.seed,
        "cases_in_source": result["cases_in_source"],
        "excluded_case_ids": result["excluded_case_ids"],
        "source_failures": result["source_failures"],
        "summary": result["summary"],
    }
    (output / "summary.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "excluded_cases": len(result["excluded_case_ids"]),
        "source_failures": len(result["source_failures"]),
        "held_out": [row for row in result["summary"] if row["split"] == "test"],
        "output_dir": str(output),
    }, indent=2))


if __name__ == "__main__":
    main()
