"""Run the implemented TagGraph retrieval experiments with one interface."""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = {
    1: ("source_coverage", "source_coverage"),
    2: ("query_to_tag_matching", "query_to_tag_matching"),
    3: ("tag_text_fusion", "tag_text_fusion"),
    4: ("hierarchy_expansion", "hierarchy_expansion"),
    5: ("ranking", "ranking"),
    6: ("ranking_methods", "ranking_methods"),
    7: ("filter_rank_interaction", "filter_rank_interaction"),
    10: ("failure_analysis", "failure_analysis"),
}
NEURAL_EXPERIMENTS = {5, 6, 7}


def default_output_root() -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return ROOT / "artifacts/evaluation_results/reviewer_runs" / stamp


def build_command(
    experiment: int,
    *,
    output_root: Path,
    python: str,
    smoke: bool,
    benchmarks: Iterable[str],
    allow_download: bool,
) -> list[str]:
    module_name, directory_name = EXPERIMENTS[experiment]
    command = [
        python,
        "-m",
        f"src.evaluations.tag_graph.retrieval.experiments.{module_name}",
    ]
    output = output_root / directory_name
    if experiment == 10:
        command.extend(
            [
                "--results",
                str(output_root / "filter_rank_interaction/per_query.csv"),
                "--output-dir",
                str(output),
                "--corpus-version",
                "relation_hierarchy_v1",
            ]
        )
        return command
    command.extend(
        [
            "--corpus-version",
            "relation_hierarchy_v1",
            "--output-dir",
            str(output),
        ]
    )
    for benchmark in benchmarks:
        command.extend(["--benchmark", benchmark])
    if smoke:
        command.append("--smoke")
    if allow_download and experiment in NEURAL_EXPERIMENTS:
        command.append("--allow-download")
    return command


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiments",
        type=int,
        nargs="+",
        choices=tuple(EXPERIMENTS),
        default=list(range(1, 8)),
    )
    parser.add_argument(
        "--benchmark",
        action="append",
        choices=("atant", "locomo", "longmemeval", "longmemeval_s_cleaned"),
    )
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--list", action="store_true")
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    if args.list:
        for number, (module_name, _) in EXPERIMENTS.items():
            print(f"{number}: {module_name}")
        return 0
    if args.smoke and 10 in args.experiments:
        raise SystemExit("Experiment 10 analyzes a full Experiment 7 result; omit --smoke")
    output_root = (args.output_root or default_output_root()).resolve()
    if (
        10 in args.experiments
        and 7 not in args.experiments
        and not (output_root / "filter_rank_interaction/per_query.csv").is_file()
        and not args.dry_run
    ):
        raise SystemExit(
            "Experiment 10 needs Experiment 7's per_query.csv under --output-root"
        )
    benchmarks = tuple(args.benchmark or ())
    for experiment in args.experiments:
        command = build_command(
            experiment,
            output_root=output_root,
            python=args.python,
            smoke=args.smoke,
            benchmarks=benchmarks,
            allow_download=args.allow_download,
        )
        print(f"[Experiment {experiment}] {shlex.join(command)}", flush=True)
        if not args.dry_run:
            output_root.mkdir(parents=True, exist_ok=True)
            subprocess.run(command, cwd=ROOT, check=True)
    print(f"Outputs: {output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
