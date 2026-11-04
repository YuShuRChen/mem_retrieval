"""Select one TagGraph filtering policy jointly across ingestion models.

This is a label-safe post-processing step over completed tier-filter matrix
runs.  Configuration selection uses development rows only.  Evaluation rows
are copied after the shared policy has been frozen.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[5]
DEFAULT_RESULTS_ROOT = ROOT / "artifacts/evaluation_results/reviewer_full"
DEFAULT_OUTPUT_DIR = DEFAULT_RESULTS_ROOT / "joint_filter_selection"
DEFAULT_MODELS = ("qwen3-small", "gemma")
DEFAULT_RUN_NAME = "tier_filter_matrix_exhaustive"
STANDARD_POOL = "compact::current_body_fringe_dense_top96"
CEILING_POOL = "ceiling::all_notes"
EXACT_BENCHMARKS = ("locomo", "longmemeval", "longmemeval_s_cleaned")


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _mean(values: Iterable[float]) -> float:
    values = tuple(values)
    return sum(values) / len(values)


def _joint_rows(
    selections: Mapping[str, Sequence[Mapping[str, str]]],
) -> list[dict[str, Any]]:
    by_model = {
        model: {
            (row["candidate_pool"], row["strategy"]): row for row in rows
        }
        for model, rows in selections.items()
    }
    shared = set.intersection(*(set(rows) for rows in by_model.values()))
    output = []
    for pool, strategy in shared:
        rows = [by_model[model][(pool, strategy)] for model in sorted(by_model)]
        pool_every = [float(row["macro_pool_every_gold"]) for row in rows]
        auc = [float(row["macro_every_gold_curve_auc"]) for row in rows]
        required = [float(row["macro_mean_required_fraction"]) for row in rows]
        candidate = [float(row["macro_candidate_fraction"]) for row in rows]
        output.append(
            {
                "candidate_pool": pool,
                "strategy": strategy,
                "worst_model_pool_every_gold": min(pool_every),
                "mean_model_pool_every_gold": _mean(pool_every),
                "worst_model_every_gold_curve_auc": min(auc),
                "mean_model_every_gold_curve_auc": _mean(auc),
                "worst_model_required_fraction": max(required),
                "mean_model_required_fraction": _mean(required),
                "worst_model_candidate_fraction": max(candidate),
                "mean_model_candidate_fraction": _mean(candidate),
            }
        )
    return output


def _strategy_preference(strategy: str) -> tuple[int, str]:
    # Full-path-first expresses the intended method when two orders are
    # empirically tied.  It does not use evaluation labels.
    return (0 if "_full_first_" in strategy else 1, strategy)


def _selection_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        -float(row["worst_model_pool_every_gold"]),
        -float(row["worst_model_every_gold_curve_auc"]),
        -float(row["mean_model_every_gold_curve_auc"]),
        float(row["worst_model_required_fraction"]),
        float(row["mean_model_required_fraction"]),
        float(row["worst_model_candidate_fraction"]),
        float(row["mean_model_candidate_fraction"]),
        _strategy_preference(str(row["strategy"])),
        str(row["candidate_pool"]),
    )


def select_joint_policy(
    rows: Sequence[Mapping[str, Any]], *, pool: str
) -> dict[str, Any]:
    eligible = [row for row in rows if row["candidate_pool"] == pool]
    if not eligible:
        raise ValueError(f"candidate pool is absent from joint inputs: {pool}")
    return dict(min(eligible, key=_selection_key))


def _evaluation_rows(
    summaries: Mapping[str, Sequence[Mapping[str, str]]],
    *,
    policy_name: str,
    pool: str,
    strategy: str,
) -> list[dict[str, Any]]:
    output = []
    for model, rows in sorted(summaries.items()):
        for row in rows:
            if (
                row["scope"] == "evaluation"
                and row["benchmark"] in EXACT_BENCHMARKS
                and row["candidate_pool"] == pool
                and row["strategy"] == strategy
            ):
                output.append(
                    {
                        "policy": policy_name,
                        "ingestion_model": model,
                        **row,
                    }
                )
    return output


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--run-name", default=DEFAULT_RUN_NAME)
    parser.add_argument("--ingestion-model", action="append", dest="models")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    models = tuple(args.models or DEFAULT_MODELS)
    selections: dict[str, list[dict[str, str]]] = {}
    summaries: dict[str, list[dict[str, str]]] = {}
    for model in models:
        directory = args.results_root / model / args.run_name
        selections[model] = _read_csv(directory / "development_selection.csv")
        summaries[model] = _read_csv(directory / "summary.csv")

    rows = _joint_rows(selections)
    standard = select_joint_policy(rows, pool=STANDARD_POOL)
    ceiling = select_joint_policy(rows, pool=CEILING_POOL)
    exploratory = dict(min(rows, key=_selection_key))
    evaluation = [
        *_evaluation_rows(
            summaries,
            policy_name="standard",
            pool=str(standard["candidate_pool"]),
            strategy=str(standard["strategy"]),
        ),
        *_evaluation_rows(
            summaries,
            policy_name="recall_ceiling",
            pool=str(ceiling["candidate_pool"]),
            strategy=str(ceiling["strategy"]),
        ),
    ]

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    _write_csv(output / "joint_development_selection.csv", sorted(rows, key=_selection_key))
    _write_csv(output / "evaluation_summary.csv", evaluation)
    selected = {
        "status": "complete",
        "selection_scope": "development only",
        "ingestion_models": models,
        "selection_objective": [
            "maximize worst-model all-gold candidate retention",
            "maximize worst-model every-gold coverage-curve AUC",
            "maximize mean-model every-gold coverage-curve AUC",
            "minimize worst-model and mean required fraction",
            "minimize candidate fraction",
        ],
        "standard": standard,
        "recall_ceiling": ceiling,
        "exploratory_best_pool": exploratory,
        "evaluation_labels_used_for_selection": False,
    }
    (output / "selected.json").write_text(
        json.dumps(selected, indent=2) + "\n", encoding="utf-8"
    )
    (output / "run.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "experiment": "taggraph_joint_filter_selection_v1",
                "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
                "source_run": args.run_name,
                "source_results_root": str(args.results_root),
                "ingestion_models": models,
                "joint_configurations": len(rows),
                "gold_use": "development selection and evaluation measurement",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
