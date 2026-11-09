"""Run the implemented TagGraph retrieval experiments with one interface."""

from __future__ import annotations

import argparse
import json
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
}
NEURAL_EXPERIMENTS = {2, 3, 4, 5}
INGESTION_MODELS = ("qwen3-small", "gemma")
BENCHMARKS = ("atant", "locomo", "longmemeval", "longmemeval_s_cleaned")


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
    corpus_root: Path | None = None,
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
    if corpus_root is not None:
        command.extend(["--corpus-root", str(corpus_root.resolve())])
    if experiment == 5:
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


def _ranking_candidate_arguments(model_root: Path) -> list[str]:
    arguments = [
        "--candidate-results",
        str(model_root / "tag_text_fusion/every/channel_candidates.csv"),
        "--candidate-condition",
        "tags_gated_facet",
    ]
    completed_case_supplement = (
        model_root
        / "tag_text_fusion_current/every/newly_completed_s_cleaned_cases/"
        "channel_candidates.csv"
    )
    if completed_case_supplement.is_file():
        arguments.extend(["--candidate-results", str(completed_case_supplement)])
    return arguments


def build_ranking_shard_command(
    *,
    output_root: Path,
    python: str,
    benchmark: str,
    ingestion_model: str,
    evaluation_split: str,
    corpus_root: Path | None = None,
    allow_download: bool = False,
    smoke: bool = False,
    condition: str | None = None,
) -> list[str]:
    """Build one bounded-memory Experiment 5 benchmark shard."""
    model_root = output_root / ingestion_model
    shard_family = (
        "ranking_development_shards"
        if evaluation_split == "development"
        else "ranking_evaluation_shards"
    )
    command = [
        python,
        "-m",
        "src.evaluations.tag_graph.retrieval.experiments.ranking",
        "--ingestion-model",
        ingestion_model,
        "--corpus-version",
        "main",
        "--output-dir",
        str(model_root / shard_family / benchmark),
        "--phase",
        "last-gold-weight-search",
        "--evaluation-split",
        evaluation_split,
        "--benchmark",
        benchmark,
    ]
    command.extend(_ranking_candidate_arguments(model_root))
    if evaluation_split == "development":
        command.extend(["--search-profile", "core-base", "--summary-only"])
    elif condition:
        command.extend(["--condition", condition])
    else:
        raise ValueError("evaluation ranking shards require a frozen condition")
    if corpus_root is not None:
        command.extend(["--corpus-root", str(corpus_root.resolve())])
    if allow_download:
        command.append("--allow-download")
    if smoke:
        command.append("--smoke")
    return command


def build_ranking_aggregate_command(
    *,
    output_root: Path,
    python: str,
    benchmarks: Iterable[str],
    ingestion_model: str,
    evaluation_split: str,
    condition: str | None = None,
) -> list[str]:
    model_root = output_root / ingestion_model
    family = (
        "ranking_development" if evaluation_split == "development"
        else "ranking_evaluation"
    )
    command = [
        python,
        "-m",
        "src.evaluations.tag_graph.retrieval.experiments.aggregate_ranking_shards",
        "--input-dir",
        str(model_root / f"{family}_shards"),
        "--output-dir",
        str(model_root / family),
        "--ingestion-model",
        ingestion_model,
        "--phase",
        "last-gold-weight-search",
        "--evaluation-split",
        evaluation_split,
    ]
    for benchmark in benchmarks:
        command.extend(["--benchmark", benchmark])
    if condition is not None:
        command.extend(["--condition", condition])
    return command


def _run_or_print(command: list[str], *, dry_run: bool, label: str) -> None:
    print(f"[{label}] {shlex.join(command)}", flush=True)
    if not dry_run:
        subprocess.run(command, cwd=ROOT, check=True)


def run_memory_safe_ranking(
    *,
    output_root: Path,
    python: str,
    benchmarks: tuple[str, ...],
    ingestion_model: str,
    corpus_root: Path | None,
    allow_download: bool,
    smoke: bool,
    dry_run: bool,
) -> None:
    """Run Experiment 5 without retaining all benchmarks in one process."""
    for benchmark in benchmarks:
        command = build_ranking_shard_command(
            output_root=output_root,
            python=python,
            benchmark=benchmark,
            ingestion_model=ingestion_model,
            evaluation_split="development",
            corpus_root=corpus_root,
            allow_download=allow_download,
            smoke=smoke,
        )
        _run_or_print(
            command,
            dry_run=dry_run,
            label=f"{ingestion_model} Experiment 5 development {benchmark}",
        )
    development_aggregate = build_ranking_aggregate_command(
        output_root=output_root,
        python=python,
        benchmarks=benchmarks,
        ingestion_model=ingestion_model,
        evaluation_split="development",
    )
    _run_or_print(
        development_aggregate,
        dry_run=dry_run,
        label=f"{ingestion_model} Experiment 5 development aggregate",
    )
    if dry_run:
        print(
            "[Experiment 5 dry run] Evaluation commands use the condition "
            "selected by ranking_development/selected.json.",
            flush=True,
        )
        return
    selected_path = output_root / ingestion_model / "ranking_development/selected.json"
    selected = str(json.loads(selected_path.read_text(encoding="utf-8"))["condition"])
    for benchmark in benchmarks:
        command = build_ranking_shard_command(
            output_root=output_root,
            python=python,
            benchmark=benchmark,
            ingestion_model=ingestion_model,
            evaluation_split="evaluation",
            condition=selected,
            corpus_root=corpus_root,
            allow_download=allow_download,
            smoke=smoke,
        )
        _run_or_print(
            command,
            dry_run=False,
            label=f"{ingestion_model} Experiment 5 evaluation {benchmark}",
        )
    evaluation_aggregate = build_ranking_aggregate_command(
        output_root=output_root,
        python=python,
        benchmarks=benchmarks,
        ingestion_model=ingestion_model,
        evaluation_split="evaluation",
        condition=selected,
    )
    _run_or_print(
        evaluation_aggregate,
        dry_run=False,
        label=f"{ingestion_model} Experiment 5 evaluation aggregate",
    )


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiments",
        type=int,
        nargs="+",
        choices=tuple(EXPERIMENTS),
        default=list(EXPERIMENTS),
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
        choices=BENCHMARKS,
    )
    parser.add_argument("--output-root", type=Path)
    parser.add_argument(
        "--corpus-root",
        type=Path,
        help=(
            "Override the promoted flat corpus root. This is useful for a "
            "local pre-promotion snapshot such as "
            "data/four_pass_ingestion/relation_hierarchy_v1."
        ),
    )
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
    benchmarks = tuple(args.benchmark or BENCHMARKS)
    models = tuple(args.ingestion_model or INGESTION_MODELS)
    # Finish both corpus conditions for one experiment before moving to the
    # next stage. This makes each numbered experiment a reviewable checkpoint.
    for experiment in args.experiments:
        for ingestion_model in models:
            if experiment == 5:
                run_memory_safe_ranking(
                    output_root=output_root,
                    python=args.python,
                    benchmarks=benchmarks,
                    ingestion_model=ingestion_model,
                    corpus_root=args.corpus_root,
                    allow_download=args.allow_download,
                    smoke=args.smoke,
                    dry_run=args.dry_run,
                )
                continue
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
                    corpus_root=args.corpus_root,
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
