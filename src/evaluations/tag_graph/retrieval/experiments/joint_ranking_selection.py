"""Select one ranking condition across multiple ingestion models."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence


def _number(row: Mapping[str, str], key: str, default: float = 0.0) -> float:
    try:
        return float(row[key])
    except (KeyError, TypeError, ValueError):
        return default


def load_selection(path: Path) -> dict[str, dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return {
            row["condition"]: row
            for row in csv.DictReader(handle)
        }


def joint_rows(
    selections: Mapping[str, Mapping[str, Mapping[str, str]]],
) -> list[dict[str, Any]]:
    common = set.intersection(*(set(rows) for rows in selections.values()))
    output: list[dict[str, Any]] = []
    for condition in sorted(common):
        model_rows = [selections[model][condition] for model in sorted(selections)]
        mean_last = [
            _number(row, "macro_mean_notes_to_all_gold", float("inf"))
            for row in model_rows
        ]
        multi_last = [
            _number(row, "macro_multi_gold_mean_notes_to_all_gold", float("inf"))
            for row in model_rows
        ]
        output.append({
            "condition": condition,
            "models": len(model_rows),
            "worst_model_all_gold_reachable": min(
                _number(row, "macro_all_gold_reachable") for row in model_rows
            ),
            "worst_model_mean_notes_to_all_gold": max(mean_last),
            "mean_model_notes_to_all_gold": statistics.fmean(mean_last),
            "worst_model_multi_gold_mean_notes_to_all_gold": max(multi_last),
            "worst_model_every_at_4": min(
                _number(row, "macro_note_every_gold_at_4") for row in model_rows
            ),
            "worst_model_every_at_8": min(
                _number(row, "macro_note_every_gold_at_8") for row in model_rows
            ),
            "worst_model_every_at_12": min(
                _number(row, "macro_note_every_gold_at_12") for row in model_rows
            ),
            "worst_model_note_mrr_at_20": min(
                _number(row, "macro_note_mrr_at_20") for row in model_rows
            ),
            **{
                f"{model}_mean_notes_to_all_gold": _number(
                    selections[model][condition], "macro_mean_notes_to_all_gold"
                )
                for model in sorted(selections)
            },
        })
    return output


def selection_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
    """Worst-model-first objective; lower final-gold ranks are better."""
    return (
        float(row["worst_model_all_gold_reachable"]),
        -float(row["worst_model_mean_notes_to_all_gold"]),
        -float(row["mean_model_notes_to_all_gold"]),
        -float(row["worst_model_multi_gold_mean_notes_to_all_gold"]),
        float(row["worst_model_every_at_12"]),
        float(row["worst_model_every_at_8"]),
        float(row["worst_model_every_at_4"]),
        float(row["worst_model_note_mrr_at_20"]),
        str(row["condition"]),
    )


def parse_selection(value: str) -> tuple[str, Path]:
    model, separator, path = value.partition("=")
    if not separator or not model or not path:
        raise argparse.ArgumentTypeError("expected MODEL=development_selection.csv")
    return model, Path(path)


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError("no shared ranking conditions")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", action="append", type=parse_selection, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    selections = {
        model: load_selection(path) for model, path in args.selection
    }
    if len(selections) < 2:
        raise SystemExit("joint selection requires at least two ingestion models")
    rows = joint_rows(selections)
    selected = max(rows, key=selection_key)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(args.output_dir / "joint_selection.csv", rows)
    (args.output_dir / "selected.json").write_text(
        json.dumps({
            "condition": selected["condition"],
            "created_at": datetime.now(timezone.utc).isoformat(),
            "models": sorted(selections),
            "selection_rule": [
                "maximize worst-model all-gold reachability",
                "minimize worst-model mean final-gold rank",
                "minimize mean-model final-gold rank",
                "minimize worst-model multi-gold final-gold rank",
                "break ties with worst-model Every@12, Every@8, Every@4, and MRR@20",
            ],
            "selected_metrics": selected,
            "inputs": {
                model: str(path) for model, path in args.selection
            },
        }, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"selected {selected['condition']}")


if __name__ == "__main__":
    main()
