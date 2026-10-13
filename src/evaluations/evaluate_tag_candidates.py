"""Compare query-to-tag candidate retrieval strategies on frozen LongMemEval v6.

Usage: python -m src.evaluations.evaluate_tag_candidates --help
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from dataclasses import dataclass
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
from src.methods.tag_graph.retrieval.tag_candidates import (
    TagCandidateStrategy,
    build_tag_nodes,
    candidate_sessions,
    rank_tag_candidates,
)


@dataclass(frozen=True)
class StrategySpec:
    label: str
    strategy: TagCandidateStrategy
    depth: int | None = None
    diverse: bool = False


def _strategy_specs(max_depth: int) -> tuple[StrategySpec, ...]:
    fixed = tuple(
        StrategySpec(f"fixed_depth_{depth}", "fixed_depth", depth=depth)
        for depth in range(1, max_depth + 1)
    )
    variable = tuple(
        StrategySpec(
            strategy + ("_diverse" if diverse else ""),
            strategy,
            diverse=diverse,
        )
        for strategy in ("full_path", "deepest_backoff", "mixed", "specificity")
        for diverse in (False, True)
    )
    return fixed + variable


def _summaries(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    candidate_groups: dict[tuple[str, int, str], list[dict[str, Any]]] = defaultdict(list)
    rank_groups: dict[tuple[str, int, float, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        candidate_groups[(row["strategy"], row["tag_budget"], row["split"])].append(row)
        rank_groups[(row["strategy"], row["tag_budget"], row["bonus"], row["split"])].append(row)

    candidate_summary = []
    for (strategy, budget, split), group_with_bonus in sorted(candidate_groups.items()):
        group = [row for row in group_with_bonus if row["bonus"] == 0]
        candidate_summary.append({
            "strategy": strategy,
            "tag_budget": budget,
            "split": split,
            "queries": len(group),
            "mean_selected_tags": mean(row["selected_tag_count"] for row in group),
            "mean_tag_sessions": mean(row["tag_session_count"] for row in group),
            "tag_all_gold": mean(row["tag_all_gold"] for row in group),
            "tag_any_gold": mean(row["tag_any_gold"] for row in group),
            "mean_combined_sessions": mean(row["combined_session_count"] for row in group),
            "combined_all_gold": mean(row["combined_all_gold"] for row in group),
            "combined_any_gold": mean(row["combined_any_gold"] for row in group),
        })

    ranking_summary = [
        {
            "strategy": strategy,
            "tag_budget": budget,
            "bonus": bonus,
            "split": split,
            "queries": len(group),
            "all_gold_at_5": mean(row["top5_all_gold"] for row in group),
            "any_gold_at_5": mean(row["top5_any_gold"] for row in group),
            "mean_gold_recall_at_5": mean(row["top5_gold_recall"] for row in group),
            "mrr_at_5": mean(row["reciprocal_rank_at_5"] for row in group),
            "mean_combined_sessions": mean(row["combined_session_count"] for row in group),
        }
        for (strategy, budget, bonus, split), group in sorted(rank_groups.items())
    ]
    return candidate_summary, ranking_summary


def evaluate(
    *,
    records: list[dict[str, Any]],
    corpus_root: Path,
    tag_budgets: tuple[int, ...] = (1, 3, 5, 10),
    bonuses: tuple[float, ...] = (0.0, 0.05, 0.1, 0.2, 0.4),
    max_depth: int = 5,
    seed: str = "longmemeval-v6-filter-v1",
    test_fraction: float = 0.2,
    expected_model: str | None = None,
    expected_note_identity_version: str | None = None,
) -> dict[str, Any]:
    """Evaluate candidate tags, session expansion, and a binary tag-source bonus."""
    if not tag_budgets or any(value < 1 for value in tag_budgets):
        raise ValueError("tag_budgets must be positive")
    if not bonuses or any(not math.isfinite(value) or value < 0 for value in bonuses):
        raise ValueError("bonuses must be finite and nonnegative")
    if 0.0 not in bonuses:
        raise ValueError("bonuses must include zero")
    if max_depth < 1:
        raise ValueError("max_depth must be positive")
    tag_budgets = tuple(sorted(set(tag_budgets)))
    bonuses = tuple(sorted(set(bonuses)))
    specs = _strategy_specs(max_depth)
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
        indexed = frozenset(session.session_id for session in sessions)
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
        flat_tags = session_filter.filter(query, mode="tags")
        ranker = SessionRanker(sessions)
        base_scores = ranker.score_all(query)
        nodes = build_tag_nodes(sessions)

        configurations: list[tuple[str, int, tuple[Any, ...], frozenset[str]]] = [
            ("body_only", 0, (), frozenset()),
            ("flat_session_tags", 0, (), flat_tags),
        ]
        for spec in specs:
            ranked_tags = rank_tag_candidates(
                query,
                nodes,
                strategy=spec.strategy,
                depth=spec.depth,
                diverse=spec.diverse,
                limit=max(tag_budgets),
            )
            for budget in tag_budgets:
                selected = ranked_tags[:budget]
                configurations.append((
                    spec.label, budget, selected, candidate_sessions(selected),
                ))

        for strategy, budget, selected, tag_sessions in configurations:
            combined = body | tag_sessions
            selected_ids = [item.node.node_id for item in selected]
            for bonus in bonuses:
                ranked = ranker.rank_with_tag_bonus(
                    base_scores, combined, tag_sessions, bonus=bonus,
                )
                top = frozenset(ranked[:5])
                first_gold = next(
                    (position for position, session_id in enumerate(ranked[:5], start=1)
                     if session_id in gold),
                    None,
                )
                rows.append({
                    "case_id": case_id,
                    "question_type": str(record.get("question_type") or "unknown"),
                    "split": split,
                    "strategy": strategy,
                    "tag_budget": budget,
                    "bonus": bonus,
                    "total_sessions": len(sessions),
                    "selected_tag_count": len(selected),
                    "tag_session_count": len(tag_sessions),
                    "combined_session_count": len(combined),
                    "gold_session_count": len(gold),
                    "tag_all_gold": gold <= tag_sessions,
                    "tag_any_gold": bool(gold & tag_sessions),
                    "combined_all_gold": gold <= combined,
                    "combined_any_gold": bool(gold & combined),
                    "top5_all_gold": gold <= top,
                    "top5_any_gold": bool(gold & top),
                    "top5_gold_recall": len(gold & top) / len(gold),
                    "reciprocal_rank_at_5": 1 / first_gold if first_gold else 0.0,
                    "selected_tag_ids": selected_ids,
                    "gold_session_ids": sorted(gold),
                    "top5_session_ids": list(ranked[:5]),
                    "missing_gold_session_ids": sorted(gold - top),
                })

    candidate_summary, ranking_summary = _summaries(rows)
    explicit = {spec.label for spec in specs}
    candidate_dev = [
        row for row in candidate_summary
        if row["split"] == "development" and row["strategy"] in explicit
    ]
    selected_candidate = max(
        candidate_dev,
        key=lambda row: (
            row["combined_all_gold"], row["tag_all_gold"], row["tag_any_gold"],
            -row["mean_combined_sessions"], -row["mean_tag_sessions"],
            -row["tag_budget"],
        ),
    )
    rank_dev = [
        row for row in ranking_summary
        if row["split"] == "development" and row["strategy"] in explicit
    ]
    selected_ranking = max(
        rank_dev,
        key=lambda row: (
            row["all_gold_at_5"], row["mean_gold_recall_at_5"],
            row["mrr_at_5"], row["any_gold_at_5"],
            -row["mean_combined_sessions"], -row["tag_budget"], -row["bonus"],
        ),
    )
    chosen_key = (
        selected_ranking["strategy"], selected_ranking["tag_budget"],
        selected_ranking["bonus"],
    )
    baseline = {
        (row["split"], row["case_id"]): row
        for row in rows
        if row["strategy"] == "body_only" and row["bonus"] == 0
    }
    selected_rows = []
    for row in rows:
        if (row["strategy"], row["tag_budget"], row["bonus"]) != chosen_key:
            continue
        reference = baseline[(row["split"], row["case_id"])]
        selected_rows.append({
            **row,
            "baseline_top5_all_gold": reference["top5_all_gold"],
            "baseline_top5_any_gold": reference["top5_any_gold"],
            "baseline_top5_gold_recall": reference["top5_gold_recall"],
            "baseline_reciprocal_rank_at_5": reference["reciprocal_rank_at_5"],
            "all_gold_change": int(row["top5_all_gold"]) - int(reference["top5_all_gold"]),
            "any_gold_change": int(row["top5_any_gold"]) - int(reference["top5_any_gold"]),
            "gold_recall_change": row["top5_gold_recall"] - reference["top5_gold_recall"],
            "reciprocal_rank_change": (
                row["reciprocal_rank_at_5"] - reference["reciprocal_rank_at_5"]
            ),
        })
    return {
        "rows": rows,
        "selected_rows": selected_rows,
        "candidate_summary": candidate_summary,
        "ranking_summary": ranking_summary,
        "selected_candidate": selected_candidate,
        "selected_ranking": selected_ranking,
        "strategy_specs": specs,
        "tag_budgets": tag_budgets,
        "bonuses": bonuses,
        "max_depth": max_depth,
        "excluded_case_ids": sorted(excluded),
        "source_failures": failures,
        "cases_in_source": len(records),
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
    parser.add_argument("--tag-budgets", type=int, nargs="+", default=(1, 3, 5, 10))
    parser.add_argument("--bonuses", type=float, nargs="+", default=(0, 0.05, 0.1, 0.2, 0.4))
    parser.add_argument("--max-depth", type=int, default=5)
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
        tag_budgets=tuple(args.tag_budgets),
        bonuses=tuple(args.bonuses),
        max_depth=args.max_depth,
        seed=args.seed,
        test_fraction=args.test_fraction,
        expected_model=args.model,
        expected_note_identity_version=args.note_identity_version,
    )
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    _write_csv(output / "candidate_summary.csv", result["candidate_summary"], [
        "strategy", "tag_budget", "split", "queries", "mean_selected_tags",
        "mean_tag_sessions", "tag_all_gold", "tag_any_gold",
        "mean_combined_sessions", "combined_all_gold", "combined_any_gold",
    ])
    _write_csv(output / "ranking_summary.csv", result["ranking_summary"], [
        "strategy", "tag_budget", "bonus", "split", "queries",
        "all_gold_at_5", "any_gold_at_5", "mean_gold_recall_at_5", "mrr_at_5",
        "mean_combined_sessions",
    ])
    _write_csv(output / "selected_per_query.csv", result["selected_rows"], [
        "case_id", "question_type", "split", "strategy", "tag_budget", "bonus",
        "total_sessions", "selected_tag_count", "tag_session_count",
        "combined_session_count", "gold_session_count", "tag_all_gold",
        "tag_any_gold", "combined_all_gold", "combined_any_gold",
        "top5_all_gold", "top5_any_gold", "top5_gold_recall",
        "reciprocal_rank_at_5", "selected_tag_ids", "gold_session_ids",
        "top5_session_ids", "missing_gold_session_ids",
        "baseline_top5_all_gold", "baseline_top5_any_gold",
        "baseline_top5_gold_recall", "baseline_reciprocal_rank_at_5",
        "all_gold_change", "any_gold_change", "gold_recall_change",
        "reciprocal_rank_change",
    ])
    metadata = {
        "status": "exploratory_preliminary",
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "caveat": _corpus_caveat(result["corpus_identity"]),
        "dataset": str(args.dataset.resolve()),
        "dataset_sha256": _sha256_file(args.dataset),
        "corpus_root": str(args.corpus_root.resolve()),
        "corpus_git_commit": _git_head(args.corpus_root),
        "code_file_sha256": {
            name: _sha256_file(path)
            for name, path in {
                "tag_candidates": Path(__file__).resolve().parents[1]
                / "methods/tag_graph/retrieval/tag_candidates.py",
                "ranking": Path(__file__).resolve().parents[1]
                / "methods/tag_graph/retrieval/ranking.py",
                "filtering": Path(__file__).resolve().parents[1]
                / "methods/tag_graph/retrieval/filtering.py",
                "v6_session_index": Path(__file__).resolve().parent
                / "retrieval/filtering/longmemeval_v6.py",
                "evaluation": Path(__file__).resolve(),
            }.items()
        },
        "tag_budgets": list(result["tag_budgets"]),
        "bonuses": list(result["bonuses"]),
        "max_depth": result["max_depth"],
        "test_fraction": args.test_fraction,
        "split_seed": args.seed,
        "corpus_identity": result["corpus_identity"],
        "cases_in_source": result["cases_in_source"],
        "excluded_case_ids": result["excluded_case_ids"],
        "source_failures": result["source_failures"],
        "strategies": [spec.__dict__ for spec in result["strategy_specs"]],
        "candidate_selection_rule": (
            "maximize development body-union all-gold, then tag-only all-gold, "
            "tag-only any-gold, then minimize sessions and tag budget"
        ),
        "ranking_selection_rule": (
            "maximize development all-gold@5, then mean gold recall@5, MRR@5, "
            "any-gold@5, then minimize sessions, tag budget, and bonus"
        ),
        "selected_candidate": result["selected_candidate"],
        "selected_ranking": result["selected_ranking"],
        "candidate_summary": result["candidate_summary"],
        "ranking_summary": result["ranking_summary"],
    }
    (output / "summary.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    selected = result["selected_ranking"]
    print(json.dumps({
        "selected_candidate": result["selected_candidate"],
        "selected_ranking": selected,
        "selected_test": [
            row for row in result["ranking_summary"]
            if row["split"] == "test"
            and row["strategy"] == selected["strategy"]
            and row["tag_budget"] == selected["tag_budget"]
            and row["bonus"] == selected["bonus"]
        ],
        "excluded_cases": len(result["excluded_case_ids"]),
        "source_failures": len(result["source_failures"]),
        "output_dir": str(output),
    }, indent=2))


if __name__ == "__main__":
    main()
