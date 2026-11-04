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
}
NEURAL_EXPERIMENTS = {2, 3, 4, 5, 6}
INGESTION_MODELS = ("qwen3-small", "gemma")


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
    ingestion_model: str,
    filter_track: str | None = None,
) -> list[str]:
    module_name, directory_name = EXPERIMENTS[experiment]
    command = [
        python,
        "-m",
        f"src.evaluations.tag_graph.retrieval.experiments.{module_name}",
    ]
    model_root = output_root / ingestion_model
    output = (
        model_root / directory_name / filter_track
        if experiment in {3, 4} and filter_track
        else model_root / directory_name
    )
    command.extend(
        [
            "--ingestion-model",
            ingestion_model,
            "--corpus-version",
            "main",
            "--output-dir",
            str(output),
        ]
    )
    if experiment == 6:
        command.extend(
            ["--experiment5-selection", str(model_root / "ranking/selected.json")]
        )
    if experiment in {5, 6}:
        primary_candidates = (
            model_root / "tag_text_fusion/every/channel_candidates.csv"
        )
        command.extend(
            [
                "--candidate-results",
                str(primary_candidates),
                "--candidate-condition",
                "tags_gated_facet",
            ]
        )
        completed_case_supplement = (
            model_root
            / "tag_text_fusion_current/every/newly_completed_s_cleaned_cases/"
            "channel_candidates.csv"
        )
        if completed_case_supplement.is_file():
            command.extend(
                ["--candidate-results", str(completed_case_supplement)]
            )
    if experiment in {3, 4}:
        track = filter_track or "every"
        command.extend(
            [
                "--experiment2-selection",
                str(
                    model_root
                    / f"query_to_tag_matching/note_filtering/dense/selected_{track}.json"
                ),
                "--selection-objective",
                track,
            ]
        )
    for benchmark in benchmarks:
        command.extend(["--benchmark", benchmark])
    if smoke:
        command.append("--smoke")
    if allow_download and experiment in NEURAL_EXPERIMENTS:
        command.append(
            "--allow-model-download" if experiment in {2, 3, 4} else "--allow-download"
        )
    return command


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiments",
        type=int,
        nargs="+",
        choices=tuple(EXPERIMENTS),
        default=list(range(1, 7)),
    )
    parser.add_argument(
        "--ingestion-model",
        action="append",
        choices=INGESTION_MODELS,
        help="Repeat to select ingestion models; defaults to both.",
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
    output_root = (args.output_root or default_output_root()).resolve()
    benchmarks = tuple(args.benchmark or ())
    models = tuple(args.ingestion_model or INGESTION_MODELS)
    # Finish both corpus conditions for one experiment before moving to the
    # next stage. This makes each numbered experiment a reviewable checkpoint.
    for experiment in args.experiments:
        for ingestion_model in models:
            tracks: tuple[str | None, ...] = (
            ("any", "every") if experiment in {3, 4} else (None,)
            )
            for filter_track in tracks:
                command = build_command(
                    experiment,
                    output_root=output_root,
                    python=args.python,
                    smoke=args.smoke,
                    benchmarks=benchmarks,
                    allow_download=args.allow_download,
                    ingestion_model=ingestion_model,
                    filter_track=filter_track,
                )
                label = (
                    f" {filter_track}" if filter_track is not None else ""
                )
                print(
                    f"[{ingestion_model} Experiment {experiment}{label}] "
                    f"{shlex.join(command)}",
                    flush=True,
                )
                if not args.dry_run:
                    output_root.mkdir(parents=True, exist_ok=True)
                    subprocess.run(command, cwd=ROOT, check=True)
    print(f"Outputs: {output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
