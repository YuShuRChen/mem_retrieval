"""Aggregate memory-safe per-benchmark Experiment 5 ranking shards."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.evaluations.tag_graph.retrieval.experiments.ranking import (
    _write_csv,
    build_conditions,
    build_last_gold_weight_conditions,
    select_condition,
    select_operating_points,
)


BENCHMARKS = ("atant", "locomo", "longmemeval", "longmemeval_s_cleaned")
STRING_FIELDS = {
    "benchmark", "condition", "family", "representation",
    "deterministic_profile", "strategy", "session_mode",
    "evaluation_split", "ingestion_model",
}


def _typed_row(row: Mapping[str, str]) -> dict[str, Any]:
    output: dict[str, Any] = dict(row)
    for key, value in tuple(output.items()):
        if key in STRING_FIELDS:
            continue
        if value == "":
            output[key] = None
            continue
        try:
            output[key] = float(value)
        except (TypeError, ValueError):
            pass
    return output


def load_shards(input_dir: Path, benchmarks: Sequence[str]) -> list[dict[str, Any]]:
    rows = []
    for benchmark in benchmarks:
        path = input_dir / benchmark / "summary.csv"
        if not path.is_file():
            raise FileNotFoundError(f"missing ranking shard: {path}")
        with path.open(newline="", encoding="utf-8") as handle:
            shard = [_typed_row(row) for row in csv.DictReader(handle)]
        if not shard or {str(row["benchmark"]) for row in shard} != {benchmark}:
            raise ValueError(f"invalid benchmark identity in {path}")
        rows.extend(shard)
    return rows


def aggregate_development(
    rows: Sequence[Mapping[str, Any]],
    output_dir: Path,
    ingestion_model: str,
    phase: str,
    benchmarks: Sequence[str],
) -> str:
    normalized, selection_rows = select_condition(rows)
    operating_points = select_operating_points(
        selection_rows, normalized_concentration=normalized
    )
    selected = (
        operating_points["minimum_last_gold_rank"]
        if phase == "last-gold-weight-search"
        else normalized
    )
    configurations = {
        condition.name: condition
        for condition in (
            build_last_gold_weight_conditions()
            if phase == "last-gold-weight-search"
            else build_conditions()
        )
    }
    configuration = configurations[selected]
    _write_csv(output_dir / "summary.csv", rows)
    _write_csv(output_dir / "development_selection.csv", selection_rows)
    (output_dir / "selected.json").write_text(json.dumps({
        "ingestion_model": ingestion_model,
        "condition": selected,
        "operating_points": operating_points,
        "configuration": configuration.__dict__,
        "phase": phase,
        "primary_objective": (
            "minimum mean rank of the final gold note"
            if phase == "last-gold-weight-search"
            else "maximum all-gold note concentration"
        ),
        "benchmark_weighting": (
            "equal macro average across exact-evidence benchmarks"
        ),
        "exact_evidence_selection_benchmarks": [
            benchmark for benchmark in benchmarks if benchmark != "atant"
        ],
        "atant_selection_role": "secondary answer-marker Hit@k diagnostic",
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return selected


def aggregate_evaluation(
    rows: Sequence[Mapping[str, Any]],
    output_dir: Path,
    condition: str,
    benchmarks: Sequence[str],
) -> None:
    selected_rows = [
        row for row in rows
        if row["evaluation_split"] == "evaluation" and row["condition"] == condition
    ]
    observed_benchmarks = {str(row["benchmark"]) for row in selected_rows}
    expected_benchmarks = set(benchmarks)
    if observed_benchmarks != expected_benchmarks:
        raise ValueError(
            "held-out shards do not contain the selected condition for every benchmark"
        )
    _write_csv(output_dir / "summary.csv", selected_rows)
    numeric = [
        key for key, value in selected_rows[0].items()
        if key not in STRING_FIELDS and isinstance(value, (int, float))
    ]
    macro: dict[str, Any] = {
        "condition": condition,
        "benchmarks": len(selected_rows),
        "evaluable_queries": sum(int(row["evaluable_queries"]) for row in selected_rows),
    }
    for key in numeric:
        values = [float(row[key]) for row in selected_rows if row[key] is not None]
        if values and key not in {"queries", "evaluable_queries"}:
            macro[f"macro_{key}"] = sum(values) / len(values)
    _write_csv(output_dir / "macro.csv", [macro])


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--ingestion-model", required=True)
    parser.add_argument(
        "--phase",
        choices=("all", "last-gold-weight-search"),
        default="all",
    )
    parser.add_argument(
        "--evaluation-split", choices=("development", "evaluation"), required=True
    )
    parser.add_argument("--condition")
    parser.add_argument(
        "--benchmark",
        action="append",
        choices=BENCHMARKS,
        help="Repeat to aggregate a subset; defaults to all four benchmarks.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    benchmarks = tuple(args.benchmark or BENCHMARKS)
    rows = load_shards(args.input_dir, benchmarks)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.evaluation_split == "development":
        selected = aggregate_development(
            rows,
            args.output_dir,
            args.ingestion_model,
            args.phase,
            benchmarks,
        )
    else:
        if not args.condition:
            raise SystemExit("--condition is required for evaluation aggregation")
        aggregate_evaluation(
            rows,
            args.output_dir,
            args.condition,
            benchmarks,
        )
        selected = args.condition
    (args.output_dir / "run.json").write_text(json.dumps({
        "experiment": "ranking_shard_aggregation",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "evaluation_split": args.evaluation_split,
        "phase": args.phase,
        "input_dir": str(args.input_dir),
        "ingestion_model": args.ingestion_model,
        "selected_condition": selected,
        "benchmarks": list(benchmarks),
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"selected {selected}")
    print(f"wrote {args.output_dir}")


if __name__ == "__main__":
    main()
