"""Combine lexical, tag-selection, and embedding sweeps for Experiment 2."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[5]
DEFAULT_EXPERIMENT_ROOT = (
    ROOT / "artifacts/evaluation_results/relation_hierarchy_v1/experiments"
)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _weighted_mean(
    rows: Sequence[Mapping[str, str]], field: str, weight_field: str
) -> float | None:
    present = [
        (float(row[field]), int(row[weight_field]))
        for row in rows
        if row.get(field) not in (None, "") and int(row[weight_field]) > 0
    ]
    total_weight = sum(weight for _, weight in present)
    if not total_weight:
        return None
    return sum(value * weight for value, weight in present) / total_weight


def _aggregate(
    rows: Sequence[Mapping[str, str]],
    *,
    phase: str,
    config_field: str,
    budget_field: str | None,
    any_field: str,
    all_field: str,
    exact_any_field: str,
    exact_all_field: str,
    exact_recall_field: str,
) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str, str], list[Mapping[str, str]]] = defaultdict(list)
    for row in rows:
        budget = row[budget_field] if budget_field else ""
        groups[(row.get("ingestion_model", "unknown"), row["benchmark"], row[config_field], budget)].append(row)
    output = []
    for (ingestion_model, benchmark, config, budget), group in sorted(groups.items()):
        any_candidate = _weighted_mean(group, any_field, "evaluable_queries")
        all_candidates = _weighted_mean(group, all_field, "evaluable_queries")
        candidate_recall = _weighted_mean(
            group, "mean_gold_recall", "evaluable_queries"
        )
        output.append(
            {
                "phase": phase,
                "ingestion_model": ingestion_model,
                "benchmark": benchmark,
                "configuration": config,
                "tag_budget": int(budget) if budget else None,
                "similarity_threshold": None,
                "candidate_unit": group[0]["candidate_unit"],
                "queries": sum(int(row["queries"]) for row in group),
                "evaluable_queries": sum(
                    int(row["evaluable_queries"]) for row in group
                ),
                "non_evaluable_queries": sum(
                    int(row["non_evaluable_queries"]) for row in group
                ),
                # Compatibility fields retained for earlier report readers.
                "any_gold": any_candidate,
                "all_gold": all_candidates,
                "mean_gold_recall": candidate_recall,
                "any_evidence_candidate_unit": any_candidate,
                "all_evidence_candidate_units": all_candidates,
                "mean_evidence_candidate_unit_recall": candidate_recall,
                "any_exact_evidence_note": _weighted_mean(
                    group, exact_any_field, "evaluable_queries"
                ),
                "all_exact_evidence_notes": _weighted_mean(
                    group, exact_all_field, "evaluable_queries"
                ),
                "mean_exact_evidence_note_recall": _weighted_mean(
                    group, exact_recall_field, "evaluable_queries"
                ),
                "mean_candidate_units": _weighted_mean(
                    group, "mean_candidate_units", "evaluable_queries"
                ),
                "mean_candidate_fraction": _weighted_mean(
                    group, "mean_candidate_fraction", "evaluable_queries"
                ),
                "mean_removed_fraction": _weighted_mean(
                    group, "mean_removed_fraction", "evaluable_queries"
                ),
            }
        )
    return output


def combine_summaries(
    normalization_rows: Sequence[Mapping[str, str]],
    selection_rows: Sequence[Mapping[str, str]],
    all_matching_rows: Sequence[Mapping[str, str]] = (),
    embedding_rows: Sequence[Mapping[str, str]] = (),
) -> list[dict[str, Any]]:
    """Return benchmark-level rows for all Experiment 2 sweeps under one schema."""
    rows = _aggregate(
        normalization_rows,
        phase="normalization",
        config_field="normalization",
        budget_field=None,
        any_field="any_gold_retained",
        all_field="all_gold_retained",
        exact_any_field="any_exact_evidence_note_reachable",
        exact_all_field="all_exact_evidence_notes_reachable",
        exact_recall_field="mean_exact_evidence_note_recall",
    ) + _aggregate(
        selection_rows,
        phase="tag_selection",
        config_field="strategy",
        budget_field="tag_budget",
        any_field="any_gold_reached",
        all_field="all_gold_reached",
        exact_any_field="any_exact_evidence_note_reachable",
        exact_all_field="all_exact_evidence_notes_reachable",
        exact_recall_field="mean_exact_evidence_note_recall",
    )
    if all_matching_rows:
        rows += _aggregate(
            all_matching_rows,
            phase="all_matching",
            config_field="strategy",
            budget_field=None,
            any_field="any_gold_reached",
            all_field="all_gold_reached",
            exact_any_field="any_exact_evidence_note_reachable",
            exact_all_field="all_exact_evidence_notes_reachable",
            exact_recall_field="mean_exact_evidence_note_recall",
        )
    rows += [
        {
            "phase": "embedding",
            "ingestion_model": row.get("ingestion_model", "unknown"),
            "benchmark": row["benchmark"],
            "configuration": row["configuration"],
            "tag_budget": None,
            "similarity_threshold": float(row["similarity_threshold"]),
            "candidate_unit": row["candidate_unit"],
            "queries": int(row["queries"]),
            "evaluable_queries": int(row["evaluable_queries"]),
            "non_evaluable_queries": int(row["non_evaluable_queries"]),
            "any_gold": float(row["any_gold_reached"]),
            "all_gold": float(row["all_gold_reached"]),
            "mean_gold_recall": float(row["mean_gold_recall"]),
            "any_evidence_candidate_unit": float(row["any_gold_reached"]),
            "all_evidence_candidate_units": float(row["all_gold_reached"]),
            "mean_evidence_candidate_unit_recall": float(row["mean_gold_recall"]),
            "any_exact_evidence_note": float(
                row["any_exact_evidence_note_reachable"]
            ),
            "all_exact_evidence_notes": float(
                row["all_exact_evidence_notes_reachable"]
            ),
            "mean_exact_evidence_note_recall": float(
                row["mean_exact_evidence_note_recall"]
            ),
            "mean_candidate_units": float(row["mean_candidate_units"]),
            "mean_candidate_fraction": float(row["mean_candidate_fraction"]),
            "mean_removed_fraction": float(row["mean_removed_fraction"]),
        }
        for row in embedding_rows
        if row.get("scope") == "all"
    ]
    return rows


def hybrid_budget20_misses(
    rows: Iterable[Mapping[str, str]],
) -> list[dict[str, Any]]:
    """Extract queries for which the shared hybrid reaches no gold at budget 20."""
    misses = []
    for row in rows:
        if (
            row["strategy"] != "hybrid_specificity_diverse"
            or row["evaluable"] != "True"
            or row["any_gold_reached_at_20"] != "False"
        ):
            continue
        zero = row["zero_candidates_at_20"] == "True"
        recovered = row["any_gold_reached_at_50"] == "True"
        classification = (
            "no_tag_candidates"
            if zero
            else "budget_or_ordering"
            if recovered
            else "still_missed_at_50"
        )
        misses.append(
            {
                "ingestion_model": row.get("ingestion_model", "unknown"),
                "benchmark": row["benchmark"],
                "split": row["split"],
                "case_id": row["case_id"],
                "query_id": row["query_id"],
                "question_type": row["question_type"],
                "question": row["question"],
                "gold_units": row["gold_units"],
                "gold_unit_ids": row["gold_unit_ids"],
                "candidate_units_at_20": row["candidate_units_at_20"],
                "candidate_unit_ids_at_20": row["candidate_unit_ids_at_20"],
                "zero_candidates_at_20": zero,
                "recovered_any_gold_at_50": recovered,
                "classification": classification,
            }
        )
    return sorted(
        misses,
        key=lambda row: (
            row["benchmark"], row["split"], row["case_id"], row["query_id"]
        ),
    )


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    columns = tuple(rows[0])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _display(value: Any) -> str:
    if value is None or value == "":
        return "—"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _write_markdown(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    columns = (
        "phase",
        "ingestion_model",
        "benchmark",
        "configuration",
        "tag_budget",
        "similarity_threshold",
        "evaluable_queries",
        "any_evidence_candidate_unit",
        "all_evidence_candidate_units",
        "mean_evidence_candidate_unit_recall",
        "any_exact_evidence_note",
        "all_exact_evidence_notes",
        "mean_exact_evidence_note_recall",
        "mean_candidate_units",
        "mean_candidate_fraction",
        "mean_removed_fraction",
    )
    lines = [
        "# Query-to-tag matching: complete summary",
        "",
        "Normalization, tag selection, and embedding are controlled sweeps of the same pipeline stage.",
        "",
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    lines.extend(
        "| " + " | ".join(_display(row[column]) for column in columns) + " |"
        for row in rows
    )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-root", type=Path, default=DEFAULT_EXPERIMENT_ROOT)
    parser.add_argument("--normalization-dir", type=Path)
    parser.add_argument("--tag-selection-dir", type=Path)
    parser.add_argument("--all-matching-dir", type=Path)
    parser.add_argument("--embedding-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    root = args.experiment_root
    output = args.output_dir or root / "query_to_tag_matching"
    normalization = args.normalization_dir or root / "query_normalization"
    selection = args.tag_selection_dir or root / "tag_matching"
    all_matching = args.all_matching_dir or output / "all_matching"
    embedding = args.embedding_dir or output / "embedding"
    sources = {
        "normalization_summary": normalization / "summary.csv",
        "normalization_run": normalization / "run.json",
        "tag_selection_summary": selection / "summary.csv",
        "tag_selection_per_query": selection / "per_query.csv",
        "tag_selection_run": selection / "run.json",
        "all_matching_summary": all_matching / "summary.csv",
        "all_matching_run": all_matching / "run.json",
        "embedding_summary": embedding / "summary.csv",
        "embedding_run": embedding / "run.json",
        "embedding_selected_misses": embedding / "selected_misses.csv",
    }
    for name, path in sources.items():
        if not path.is_file():
            raise SystemExit(f"missing {name}: {path}")
    source_runs = {
        name: json.loads(path.read_text(encoding="utf-8"))
        for name, path in sources.items()
        if name.endswith("_run")
    }
    statuses = {run.get("status") for run in source_runs.values()}
    if not statuses <= {"complete", "smoke"}:
        raise SystemExit("source sweeps must have status=complete or status=smoke")
    ingestion_models = {run.get("ingestion_model") for run in source_runs.values()}
    if len(ingestion_models) != 1 or None in ingestion_models:
        raise SystemExit("source sweeps must use one matching ingestion model")
    ingestion_model = ingestion_models.pop()

    rows = combine_summaries(
        _read_csv(sources["normalization_summary"]),
        _read_csv(sources["tag_selection_summary"]),
        _read_csv(sources["all_matching_summary"]),
        _read_csv(sources["embedding_summary"]),
    )
    output.mkdir(parents=True, exist_ok=True)
    _write_csv(output / "summary.csv", rows)
    _write_markdown(output / "summary.md", rows)
    misses = hybrid_budget20_misses(
        _read_csv(sources["tag_selection_per_query"])
    )
    _write_csv(output / "hybrid_budget20_any_gold_misses.csv", misses)
    embedding_misses = _read_csv(sources["embedding_selected_misses"])
    _write_csv(output / "embedding_selected_misses.csv", embedding_misses)
    manifest = {
        "status": "complete" if statuses == {"complete"} else "smoke",
        "experiment": "query_to_tag_matching",
        "ingestion_model": ingestion_model,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "implementation": {
            "path": str(Path(__file__).resolve()),
            "sha256": _sha256(Path(__file__).resolve()),
        },
        "rows": len(rows),
        "hybrid_budget20_any_gold_misses": len(misses),
        "embedding_selected_missing_units": len(embedding_misses),
        "source_files": {
            name: {"path": str(path), "sha256": _sha256(path)}
            for name, path in sources.items()
        },
        "source_runs": source_runs,
        "note": (
            "This report combines normalization, tag-selection, all-matching, "
            "and embedding sweeps of the same pipeline stage; raw per-query "
            "outputs remain in their source directories."
        ),
    }
    (output / "run.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
