"""Run Experiment 2: query-to-tag matching and build its combined report.

This is the public entry point for the experiment.  The normalization,
budget-diagnostic, all-matching, and report modules remain internal sweeps so
their individual outputs can be audited without requiring multiple commands.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Sequence

from src.evaluations.tag_graph.retrieval.experiments import (
    query_normalization,
    query_to_tag_matching_report,
    tag_matching,
)
from src.evaluations.tag_graph.retrieval.experiments.baselines import (
    BENCHMARKS,
    DEFAULT_INGESTION_MODEL,
    INGESTION_MODELS,
)


ROOT = Path(__file__).resolve().parents[5]
DEFAULT_OUTPUT_DIR = (
    ROOT
    / "artifacts/evaluation_results/relation_hierarchy_v1/experiments/query_to_tag_matching"
)
ALL_MATCHING_LIMIT = 100_000
ALL_MATCHING_STRATEGIES = (
    "full_path",
    "mixed_levels",
    "wordnet_specificity",
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark",
        action="append",
        choices=BENCHMARKS,
        help="Repeat to select benchmarks; defaults to all three.",
    )
    parser.add_argument("--ingestion-model", choices=INGESTION_MODELS, default=DEFAULT_INGESTION_MODEL)
    parser.add_argument("--corpus-version", default="main")
    parser.add_argument("--corpus-root", type=Path)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--query-limit", type=int)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run one case and at most five queries per benchmark condition.",
    )
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Rebuild the combined tables from existing sweep outputs.",
    )
    return parser.parse_args(argv)


def _common_args(args: argparse.Namespace) -> list[str]:
    values: list[str] = []
    for benchmark in args.benchmark or BENCHMARKS:
        values.extend(("--benchmark", benchmark))
    values.extend(("--corpus-version", args.corpus_version))
    values.extend(("--ingestion-model", args.ingestion_model))
    if args.corpus_root is not None:
        values.extend(("--corpus-root", str(args.corpus_root)))
    if args.limit is not None:
        values.extend(("--limit", str(args.limit)))
    if args.query_limit is not None:
        values.extend(("--query-limit", str(args.query_limit)))
    if args.smoke:
        values.append("--smoke")
    return values


def _existing_or_nested(nested: Path, legacy: Path, *, report_only: bool) -> Path:
    if report_only and not (nested / "summary.csv").is_file():
        return legacy
    return nested


def _validate_all_matching_not_truncated(directory: Path) -> None:
    path = directory / "per_query.csv"
    if not path.is_file():
        raise SystemExit(f"missing all-matching per-query output: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        truncated = [
            row
            for row in csv.DictReader(handle)
            if int(row["ranked_tag_nodes_within_max_budget"])
            >= ALL_MATCHING_LIMIT
        ]
    if truncated:
        raise SystemExit(
            "all-matching safety limit was reached; increase "
            f"ALL_MATCHING_LIMIT above {ALL_MATCHING_LIMIT}"
        )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.limit is not None and args.limit < 1:
        raise SystemExit("--limit must be positive")
    if args.query_limit is not None and args.query_limit < 1:
        raise SystemExit("--query-limit must be positive")

    output = args.output_dir
    experiment_root = output.parent
    normalization_dir = _existing_or_nested(
        output / "normalization",
        experiment_root / "query_normalization",
        report_only=args.report_only,
    )
    budget_dir = _existing_or_nested(
        output / "budget_diagnostics",
        experiment_root / "tag_matching",
        report_only=args.report_only,
    )
    all_matching_dir = output / "all_matching"

    if not args.report_only:
        common = _common_args(args)
        query_normalization.main(
            common + ["--output-dir", str(normalization_dir)]
        )
        tag_matching.main(
            common + ["--output-dir", str(budget_dir)]
        )
        all_matching_args = common + [
            item
            for strategy in ALL_MATCHING_STRATEGIES
            for item in ("--strategy", strategy)
        ]
        all_matching_args.extend(
            (
                "--tag-budget",
                str(ALL_MATCHING_LIMIT),
                "--output-dir",
                str(all_matching_dir),
            )
        )
        tag_matching.main(all_matching_args)

    _validate_all_matching_not_truncated(all_matching_dir)
    query_to_tag_matching_report.main(
        [
            "--normalization-dir",
            str(normalization_dir),
            "--tag-selection-dir",
            str(budget_dir),
            "--all-matching-dir",
            str(all_matching_dir),
            "--output-dir",
            str(output),
        ]
    )
    print(f"Experiment 2 complete: {output}", flush=True)


if __name__ == "__main__":
    main()
