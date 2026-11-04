"""Audit the compactness of frozen Experiment 3 note candidates.

This diagnostic reconstructs the candidate policy consumed by Experiments 5
and 6. It never uses gold labels to generate candidates. Gold labels are
consulted afterward to measure coverage and the number of unannotated notes
that survive filtering.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[5]
DEFAULT_FUSION_DIRS = (
    ROOT
    / "artifacts/evaluation_results/reviewer_full/qwen3-small/"
    "tag_text_fusion/every",
    ROOT
    / "artifacts/evaluation_results/reviewer_full/qwen3-small/"
    "tag_text_fusion_current/every/newly_completed_s_cleaned_cases",
)
DEFAULT_DENSE_DIAGNOSTICS = (
    ROOT
    / "artifacts/evaluation_results/reviewer_full/qwen3-small/"
    "query_to_tag_matching/note_filtering/dense/per_query.csv"
)
DEFAULT_OUTPUT_DIR = (
    ROOT
    / "artifacts/evaluation_results/reviewer_full/qwen3-small/"
    "filter_compactness_audit"
)
DEFAULT_RANKING_HELDOUT_FILES = (
    DEFAULT_OUTPUT_DIR.parent
    / "ranking_last_gold_weight_search_corrected/heldout/atant_gated_facet/selected_per_query.csv",
    DEFAULT_OUTPUT_DIR.parent
    / "ranking_last_gold_weight_search_corrected/heldout/locomo/selected_per_query.csv",
    DEFAULT_OUTPUT_DIR.parent
    / "ranking_last_gold_weight_search_corrected/heldout/longmemeval/selected_per_query.csv",
    DEFAULT_OUTPUT_DIR.parent
    / (
        "ranking_last_gold_weight_search_corrected/heldout/"
        "longmemeval_s_cleaned/selected_per_query.csv"
    ),
)

Key = tuple[str, str, str, str]


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _ids(value: str | None) -> set[str]:
    return {item for item in (value or "").split("|") if item}


def _key(row: Mapping[str, str]) -> Key:
    return (
        row["benchmark"],
        row["split"],
        row["case_id"],
        row["query_id"],
    )


def _percentile(values: Sequence[int], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(fraction * len(ordered)))
    return float(ordered[index])


def _mean(values: Iterable[float | int | bool]) -> float | None:
    clean = [float(value) for value in values]
    return statistics.mean(clean) if clean else None


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_audit_rows(
    fusion_dirs: Sequence[Path],
    *,
    dense_diagnostics: Path | None,
    scope: str,
    ranking_heldout_files: Sequence[Path] = (),
) -> list[dict[str, Any]]:
    queries: dict[Key, dict[str, str]] = {}
    metadata: dict[Key, dict[str, str]] = {}
    channels: dict[Key, dict[str, set[str]]] = defaultdict(
        lambda: defaultdict(set)
    )

    for directory in fusion_dirs:
        for row in _read_csv(directory / "queries.csv"):
            queries[_key(row)] = row
        for row in _read_csv(directory / "per_query.csv"):
            if row["condition"] == "dense_tags":
                metadata[_key(row)] = row
        for row in _read_csv(directory / "channel_candidates.csv"):
            channel = row["channel"]
            if channel == "body":
                channel = f"body_{row.get('min_overlap') or ''}"
            channels[_key(row)][channel].update(
                _ids(row["candidate_unit_ids"])
            )

    dense_rows: dict[Key, dict[str, str]] = {}
    if dense_diagnostics and dense_diagnostics.is_file():
        for row in _read_csv(dense_diagnostics):
            if (
                row["configuration"] == "dense_level_max"
                and float(row["similarity_threshold"]) == 0.15
            ):
                dense_rows[_key(row)] = row

    ranking_heldout: set[Key] = set()
    for path in ranking_heldout_files:
        for row in _read_csv(path):
            if row.get("evaluable") != "True":
                continue
            ranking_heldout.add(
                (
                    row["benchmark"],
                    row["benchmark_split"],
                    row["case_id"],
                    row["query_id"],
                )
            )

    output: list[dict[str, Any]] = []
    for key, query in sorted(queries.items()):
        info = metadata.get(key)
        if info is None:
            continue
        if scope == "ranking-heldout" and key not in ranking_heldout:
            continue
        if scope not in ("all", "ranking-heldout") and info["evaluation_split"] != scope:
            continue
        gold = _ids(query.get("gold_unit_ids"))
        if not gold:
            continue
        by_channel = channels[key]
        lexical = by_channel["lexical_tags"]
        dense = by_channel["dense_tags"]
        body = by_channel["body_1"]
        facet = by_channel["facet"]
        candidates = set(lexical) | set(dense)
        facet_gate_used = not lexical and not body
        if facet_gate_used:
            candidates.update(facet)
        retained = candidates & gold
        dense_info = dense_rows.get(key, {})
        total = int(info["total_units"])
        output.append(
            {
                "benchmark": key[0],
                "split": key[1],
                "evaluation_split": scope
                if scope == "ranking-heldout"
                else info["evaluation_split"],
                "case_id": key[2],
                "query_id": key[3],
                "question_type": query.get("question_type", ""),
                "question": query.get("question", ""),
                "total_notes": total,
                "gold_notes": len(gold),
                "candidate_notes": len(candidates),
                "unannotated_survivors": len(candidates - gold),
                "candidate_fraction": len(candidates) / total if total else 0.0,
                "removed_fraction": 1 - len(candidates) / total if total else 0.0,
                "lexical_candidates": len(lexical),
                "dense_candidates": len(dense),
                "lexical_dense_overlap": len(lexical & dense),
                "dense_only_candidates": len(dense - lexical),
                "body_overlap_1_candidates": len(body),
                "facet_candidates": len(facet),
                "facet_gate_used": facet_gate_used,
                "facet_added_gold": bool((facet - lexical - dense) & gold)
                if facet_gate_used
                else False,
                "any_gold_retained": bool(retained),
                "every_gold_retained": gold <= candidates,
                "gold_recall": len(retained) / len(gold),
                "gold_needs_dense_beyond_lexical": bool((gold & dense) - lexical),
                "gold_only_recovered_by_dense": not bool(gold & lexical)
                and bool(gold & dense),
                "available_leaf_tags": dense_info.get("available_leaf_tags", ""),
                "selected_dense_tags": dense_info.get("selected_dense_tags", ""),
                "top_dense_similarity": dense_info.get("top_dense_similarity", ""),
                "top_dense_tag_id": dense_info.get("top_dense_tag_id", ""),
                "top_10_dense_tag_ids": dense_info.get("top_10_dense_tag_ids", ""),
                "gold_note_ids": "|".join(sorted(gold)),
            }
        )
    return output


def summarize(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["benchmark"])].append(row)
    summaries: list[dict[str, Any]] = []
    for benchmark, group in sorted(grouped.items()):
        candidate_counts = [int(row["candidate_notes"]) for row in group]
        summaries.append(
            {
                "benchmark": benchmark,
                "queries": len(group),
                "any_gold_retained": _mean(
                    bool(row["any_gold_retained"]) for row in group
                ),
                "every_gold_retained": _mean(
                    bool(row["every_gold_retained"]) for row in group
                ),
                "mean_gold_recall": _mean(float(row["gold_recall"]) for row in group),
                "mean_gold_notes": _mean(int(row["gold_notes"]) for row in group),
                "mean_candidate_notes": _mean(candidate_counts),
                "median_candidate_notes": statistics.median(candidate_counts),
                "p95_candidate_notes": _percentile(candidate_counts, 0.95),
                "mean_candidate_fraction": _mean(
                    float(row["candidate_fraction"]) for row in group
                ),
                "mean_removed_fraction": _mean(
                    float(row["removed_fraction"]) for row in group
                ),
                "mean_unannotated_survivors": _mean(
                    int(row["unannotated_survivors"]) for row in group
                ),
                "candidates_per_gold_note": sum(candidate_counts)
                / sum(int(row["gold_notes"]) for row in group),
                "mean_lexical_candidates": _mean(
                    int(row["lexical_candidates"]) for row in group
                ),
                "mean_dense_candidates": _mean(
                    int(row["dense_candidates"]) for row in group
                ),
                "mean_dense_only_candidates": _mean(
                    int(row["dense_only_candidates"]) for row in group
                ),
                "queries_needing_dense_beyond_lexical": sum(
                    bool(row["gold_needs_dense_beyond_lexical"]) for row in group
                ),
                "queries_only_recovered_by_dense": sum(
                    bool(row["gold_only_recovered_by_dense"]) for row in group
                ),
                "facet_gate_queries": sum(
                    bool(row["facet_gate_used"]) for row in group
                ),
                "facet_gate_gold_recoveries": sum(
                    bool(row["facet_added_gold"]) for row in group
                ),
            }
        )
    return summaries


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fusion-dir", action="append", type=Path)
    parser.add_argument(
        "--dense-diagnostics", type=Path, default=DEFAULT_DENSE_DIAGNOSTICS
    )
    parser.add_argument(
        "--scope",
        choices=("development", "evaluation", "ranking-heldout", "all"),
        default="ranking-heldout",
    )
    parser.add_argument("--ranking-heldout-file", action="append", type=Path)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--top-limit", type=int, default=100)
    args = parser.parse_args(argv)

    fusion_dirs = tuple(args.fusion_dir or DEFAULT_FUSION_DIRS)
    rows = load_audit_rows(
        fusion_dirs,
        dense_diagnostics=args.dense_diagnostics,
        scope=args.scope,
        ranking_heldout_files=tuple(
            args.ranking_heldout_file or DEFAULT_RANKING_HELDOUT_FILES
        ),
    )
    summaries = summarize(rows)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    _write_csv(output / "per_query.csv", rows)
    _write_csv(output / "summary.csv", summaries)
    noisiest: list[dict[str, Any]] = []
    for benchmark in sorted({str(row["benchmark"]) for row in rows}):
        benchmark_rows = [row for row in rows if row["benchmark"] == benchmark]
        noisiest.extend(
            sorted(
                benchmark_rows,
                key=lambda row: (
                    -float(row["candidate_fraction"]),
                    -int(row["unannotated_survivors"]),
                    str(row["case_id"]),
                    str(row["query_id"]),
                ),
            )[: args.top_limit]
        )
    _write_csv(output / "noisiest_queries.csv", noisiest)
    (output / "run.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "experiment": "taggraph_filter_compactness_audit_v1",
                "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
                "scope": args.scope,
                "candidate_policy": (
                    "lexical_tags union dense_tags; add facets only when "
                    "lexical tags and body overlap-1 are both empty"
                ),
                "fusion_dirs": [str(path) for path in fusion_dirs],
                "dense_diagnostics": str(args.dense_diagnostics),
                "ranking_heldout_files": [
                    str(path)
                    for path in (
                        args.ranking_heldout_file or DEFAULT_RANKING_HELDOUT_FILES
                    )
                ],
                "queries": len(rows),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
