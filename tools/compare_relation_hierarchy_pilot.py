#!/usr/bin/env python3
"""Compare the frozen and treatment corpora for the relation-hierarchy pilot."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any

import yaml

from src.evaluations.tag_graph.retrieval.filtering.longmemeval_v6 import (
    load_longmemeval_session_features,
)
from src.methods.tag_graph.retrieval.filtering import SessionFilter
from src.methods.tag_graph.retrieval.ranking import SessionRanker


def _case_ids(config_path: Path) -> tuple[str, ...]:
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    selected = payload["selection"]["benchmarks"]
    if len(selected) != 1:
        raise ValueError("Pilot config must select exactly one benchmark")
    case_ids = tuple(str(value) for value in selected[0].get("case_ids", ()))
    if not case_ids or len(case_ids) != len(set(case_ids)):
        raise ValueError("Pilot case_ids must be nonempty and unique")
    return case_ids


def _records(dataset: Path) -> dict[str, dict[str, Any]]:
    raw = json.loads(dataset.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("LongMemEval pilot dataset must be a JSON list")
    return {str(record["question_id"]): record for record in raw}


def _manifest(case_dir: Path) -> dict[str, Any]:
    return json.loads(
        (case_dir / "ingestion_manifest.json").read_text(encoding="utf-8")
    )


def _prefix_reuse(sessions) -> dict[str, float]:
    assignments: list[tuple[str, str]] = []
    frequency: Counter[tuple[int, str]] = Counter()
    for session in sessions:
        for faceted in session.faceted_tag_paths:
            facet, separator, path = faceted.partition(":")
            if not separator or path == "n/a":
                continue
            parts = tuple(part for part in path.split("/") if part)
            for depth in (2, 3):
                if len(parts) >= depth:
                    prefix = f"{facet}:{'/'.join(parts[:depth])}"
                    assignments.append((session.session_id, f"{depth}:{prefix}"))
                    frequency[(depth, prefix)] += 1
    result = {}
    for depth in (2, 3):
        relevant = [
            key for _, key in assignments if key.startswith(f"{depth}:")
        ]
        reused = sum(
            frequency[(depth, key.split(":", 1)[1])] >= 2
            for key in relevant
        )
        result[f"depth_{depth}_assignment_reuse"] = (
            reused / len(relevant) if relevant else 0.0
        )
    return result


def _evaluate_case(record: dict[str, Any], case_dir: Path) -> dict[str, Any]:
    manifest = _manifest(case_dir)
    sessions = load_longmemeval_session_features(
        record,
        case_dir,
        note_identity_version=str(manifest["note_identity_version"]),
    )
    indexed = frozenset(session.session_id for session in sessions)
    gold = frozenset(str(value) for value in record.get("answer_session_ids") or ())
    missing = gold - indexed
    if not gold or missing:
        raise ValueError(
            f"Case {record['question_id']} has unavailable gold sessions: "
            f"{sorted(missing)}"
        )
    query = str(record["question"])
    candidates = SessionFilter(sessions).filter(query, mode="tags")
    scores = SessionRanker(sessions).score_all(query)
    ranked = SessionRanker.rank(scores, candidates)
    top5 = frozenset(ranked[:5])
    first_gold = next(
        (
            position
            for position, session_id in enumerate(ranked[:5], start=1)
            if session_id in gold
        ),
        None,
    )
    total_notes = sum(session.note_count for session in sessions)
    total_paths = sum(len(session.faceted_tag_paths) for session in sessions)
    return {
        "candidate_count": len(candidates),
        "any_gold": bool(gold & candidates),
        "all_gold": gold <= candidates,
        "top5_any_gold": bool(gold & top5),
        "top5_all_gold": gold <= top5,
        "top5_gold_recall": len(gold & top5) / len(gold),
        "reciprocal_rank_at_5": 0.0 if first_gold is None else 1 / first_gold,
        "notes": total_notes,
        "unique_session_paths_per_note": (
            total_paths / total_notes if total_notes else 0.0
        ),
        **_prefix_reuse(sessions),
    }


def compare(args: argparse.Namespace) -> dict[str, Any]:
    case_ids = _case_ids(args.config)
    records = _records(args.dataset)
    hard = frozenset(case_ids[:8])
    rows = []
    for case_id in case_ids:
        if case_id not in records:
            raise ValueError(f"Pilot case is absent from the dataset: {case_id}")
        baseline = _evaluate_case(records[case_id], args.baseline_root / case_id)
        treatment = _evaluate_case(records[case_id], args.treatment_root / case_id)
        row: dict[str, Any] = {
            "case_id": case_id,
            "cohort": "hard" if case_id in hard else "control",
            "question_type": str(records[case_id].get("question_type") or "unknown"),
        }
        for prefix, values in (("baseline", baseline), ("treatment", treatment)):
            row.update({f"{prefix}_{key}": value for key, value in values.items()})
        row["all_gold_change"] = int(treatment["all_gold"]) - int(baseline["all_gold"])
        row["candidate_count_change"] = (
            treatment["candidate_count"] - baseline["candidate_count"]
        )
        rows.append(row)

    hard_rows = [row for row in rows if row["cohort"] == "hard"]
    controls = [row for row in rows if row["cohort"] == "control"]
    baseline_candidates = mean(row["baseline_candidate_count"] for row in rows)
    treatment_candidates = mean(row["treatment_candidate_count"] for row in rows)
    baseline_density = mean(
        row["baseline_unique_session_paths_per_note"] for row in rows
    )
    treatment_density = mean(
        row["treatment_unique_session_paths_per_note"] for row in rows
    )
    recovered = sum(row["all_gold_change"] > 0 for row in hard_rows)
    regressions = sum(row["all_gold_change"] < 0 for row in controls)
    candidate_ratio = (
        treatment_candidates / baseline_candidates if baseline_candidates else 1.0
    )
    density_ratio = treatment_density / baseline_density if baseline_density else 1.0
    quantitative_pass = (
        recovered >= 2
        and regressions <= 1
        and candidate_ratio <= 1.20
        and density_ratio <= 1.15
    )
    return {
        "status": (
            "quantitative_pass_pending_semantic_review"
            if quantitative_pass
            else "quantitative_threshold_not_met"
        ),
        "case_ids": list(case_ids),
        "summary": {
            "hard_cases_recovered_all_gold": recovered,
            "control_all_gold_regressions": regressions,
            "baseline_mean_candidates": baseline_candidates,
            "treatment_mean_candidates": treatment_candidates,
            "candidate_count_ratio": candidate_ratio,
            "baseline_mean_unique_session_paths_per_note": baseline_density,
            "treatment_mean_unique_session_paths_per_note": treatment_density,
            "tag_density_ratio": density_ratio,
            "baseline_any_gold": mean(row["baseline_any_gold"] for row in rows),
            "treatment_any_gold": mean(row["treatment_any_gold"] for row in rows),
            "baseline_all_gold": mean(row["baseline_all_gold"] for row in rows),
            "treatment_all_gold": mean(row["treatment_all_gold"] for row in rows),
            "baseline_top5_gold_recall": mean(
                row["baseline_top5_gold_recall"] for row in rows
            ),
            "treatment_top5_gold_recall": mean(
                row["treatment_top5_gold_recall"] for row in rows
            ),
        },
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--treatment-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compare(args)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(
        json.dumps({key: value for key, value in result.items() if key != "rows"}, indent=2)
        + "\n",
        encoding="utf-8",
    )
    rows = result["rows"]
    with (args.output / "per_case.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(result["summary"], indent=2))
    print(result["status"])


if __name__ == "__main__":
    main()
