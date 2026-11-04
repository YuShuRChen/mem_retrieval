"""Compare benchmark-agnostic query-to-tag selection strategies.

Experiment 2 freezes conservative morphological normalization.  This
experiment changes only how normalized query evidence scores hierarchical tag
paths and how many selected tags may contribute candidate units.  Gold labels
are consulted only after tag selection and candidate expansion.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from src.benchmarks.contracts import BenchmarkCase, BenchmarkQuery
from src.evaluations.tag_graph.retrieval.experiments.baselines import (
    ATANT_SPLITS,
    BENCHMARKS,
    DEFAULT_INGESTION_MODEL,
    INGESTION_MODELS,
    BenchmarkPaths,
    LoadedCondition,
    _catalog,
    _load_condition,
)
from src.evaluations.tag_graph.retrieval.experiments.query_normalization import (
    GoldEvidence,
    LoadedCaseUnits,
    _git_head,
    _gold_evidence,
    _load_case_units,
    _manifest_identity,
    _sha256,
)
from src.methods.tag_graph.retrieval.features import build_session_features
from src.methods.tag_graph.retrieval.tag_candidates import (
    build_tag_nodes,
    candidate_sessions,
)
from src.methods.tag_graph.retrieval.tag_matching import (
    TAG_MATCHING_CONFIGS as STRATEGIES,
    TagMatchingConfig as StrategySpec,
    rank_tag_matches,
)


ROOT = Path(__file__).resolve().parents[5]
DEFAULT_CORPUS_VERSION = "main"
DEFAULT_OUTPUT_DIR = (
    ROOT / "artifacts/evaluation_results/relation_hierarchy_v1/experiments/tag_matching"
)
DEFAULT_BUDGETS = (1, 3, 5, 10, 20, 50)


def _pipe(values: Iterable[str]) -> str:
    return "|".join(sorted(set(values)))


def _budget_fields(
    *,
    ranked: Sequence[Any],
    evidence: GoldEvidence,
    total_units: int,
    evaluable: bool,
    budgets: Sequence[int],
) -> dict[str, Any]:
    fields: dict[str, Any] = {}
    gold = evidence.candidate_units
    for budget in budgets:
        selected = ranked[:budget]
        candidates = candidate_sessions(selected)
        retained = candidates & gold
        retained_exact_notes = frozenset(
            note_id
            for note_id, candidate_id in evidence.candidate_by_exact_note_id.items()
            if candidate_id in candidates
        )
        suffix = f"at_{budget}"
        fields[f"selected_tags_{suffix}"] = len(selected)
        fields[f"candidate_units_{suffix}"] = len(candidates)
        fields[f"candidate_fraction_{suffix}"] = (
            len(candidates) / total_units if total_units else None
        )
        fields[f"removed_fraction_{suffix}"] = (
            1.0 - len(candidates) / total_units if total_units else None
        )
        fields[f"zero_candidates_{suffix}"] = not candidates
        fields[f"any_gold_reached_{suffix}"] = (
            bool(retained) if evaluable else None
        )
        fields[f"all_gold_reached_{suffix}"] = (
            gold <= candidates if evaluable else None
        )
        fields[f"gold_recall_{suffix}"] = (
            len(retained) / len(gold) if evaluable and gold else None
        )
        fields[f"candidate_unit_ids_{suffix}"] = _pipe(candidates)
        fields[f"retained_gold_unit_ids_{suffix}"] = _pipe(retained)
        fields[f"reachable_exact_evidence_notes_{suffix}"] = len(
            retained_exact_notes
        ) if evaluable else None
        fields[f"any_exact_evidence_note_reachable_{suffix}"] = (
            bool(retained_exact_notes) if evaluable else None
        )
        fields[f"all_exact_evidence_notes_reachable_{suffix}"] = (
            evidence.exact_note_ids <= retained_exact_notes if evaluable else None
        )
        fields[f"exact_evidence_note_recall_{suffix}"] = (
            len(retained_exact_notes) / len(evidence.exact_note_ids)
            if evaluable and evidence.exact_note_ids else None
        )
        fields[f"reachable_exact_evidence_note_ids_{suffix}"] = _pipe(
            retained_exact_notes
        )
    return fields


def _first_gold_tag_rank(ranked: Sequence[Any], gold: frozenset[str]) -> int | None:
    for rank, candidate in enumerate(ranked, start=1):
        if candidate.session_ids & gold:
            return rank
    return None


def _all_gold_tag_rank(ranked: Sequence[Any], gold: frozenset[str]) -> int | None:
    reached: set[str] = set()
    for rank, candidate in enumerate(ranked, start=1):
        reached.update(candidate.session_ids & gold)
        if gold <= reached:
            return rank
    return None


def _evaluate_query(
    *,
    benchmark: str,
    split: str,
    case: BenchmarkCase,
    query: BenchmarkQuery,
    loaded: LoadedCaseUnits,
    adapter: Any,
    nodes: Sequence[Any],
    strategy: StrategySpec,
    budgets: Sequence[int],
) -> dict[str, Any]:
    evidence = _gold_evidence(
        benchmark=benchmark,
        query=query,
        loaded=loaded,
        adapter=adapter,
    )
    gold = evidence.candidate_units
    status = evidence.status
    details = evidence.details
    started = time.perf_counter()
    ranked = rank_tag_matches(
        query.question,
        nodes,
        config=strategy,
        limit=max(budgets),
    )
    elapsed = time.perf_counter() - started
    evaluable = status == "evaluable"
    top_tags = tuple(candidate.node.node_id for candidate in ranked[:10])
    row = {
        "benchmark": benchmark,
        "split": split,
        "strategy": strategy.name,
        "candidate_unit": loaded.candidate_unit,
        "case_id": case.case_id,
        "query_id": query.query_id,
        "question_type": query.question_type,
        "question": query.question,
        "annotation_status": status,
        "annotation_details": _pipe(details),
        "gold_basis": evidence.basis,
        "evaluable": evaluable,
        "total_units": len(loaded.units),
        "available_tag_nodes": len(nodes),
        "ranked_tag_nodes_within_max_budget": len(ranked),
        "gold_units": len(gold) if evaluable else None,
        "gold_unit_ids": _pipe(gold),
        "exact_evidence_notes": len(evidence.exact_note_ids) if evaluable else None,
        "exact_evidence_note_ids": _pipe(evidence.exact_note_ids),
        "first_gold_tag_rank": _first_gold_tag_rank(ranked, gold)
        if evaluable
        else None,
        "all_gold_tag_rank": _all_gold_tag_rank(ranked, gold)
        if evaluable
        else None,
        "top_10_tag_ids": "|".join(top_tags),
        "elapsed_seconds": elapsed,
    }
    row.update(
        _budget_fields(
            ranked=ranked,
            evidence=evidence,
            total_units=len(loaded.units),
            evaluable=evaluable,
            budgets=budgets,
        )
    )
    return row


def run_condition(
    *,
    benchmark: str,
    split: str | None,
    paths: BenchmarkPaths,
    strategies: Sequence[StrategySpec],
    budgets: Sequence[int],
    case_limit: int | None,
    query_limit: int | None,
    candidate_unit: str = "note",
) -> tuple[list[dict[str, Any]], LoadedCondition]:
    condition = _load_condition(
        benchmark=benchmark,
        split=split,
        paths=paths,
        case_limit=case_limit,
        query_limit=query_limit,
    )
    rows: list[dict[str, Any]] = []
    for case in condition.cases:
        loaded = _load_case_units(
            condition=condition, case=case, candidate_unit=candidate_unit
        )
        nodes = build_tag_nodes(
            build_session_features(loaded.units, include_body=False)
        )
        for query in condition.queries_by_case.get(case.case_id, ()):
            for strategy in strategies:
                rows.append(
                    _evaluate_query(
                        benchmark=benchmark,
                        split=split or "all",
                        case=case,
                        query=query,
                        loaded=loaded,
                        adapter=condition.adapter,
                        nodes=nodes,
                        strategy=strategy,
                        budgets=budgets,
                    )
                )
    return rows, condition


def _mean(values: Iterable[Any]) -> float | None:
    present = [float(value) for value in values if value is not None and value != ""]
    return statistics.fmean(present) if present else None


def _percentile(values: Iterable[int], fraction: float) -> float | None:
    ordered = sorted(values)
    if not ordered:
        return None
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(ordered[lower])
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def summarize(
    rows: Sequence[Mapping[str, Any]],
    *,
    budgets: Sequence[int],
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["benchmark"], row["split"], row["strategy"])].append(row)
    summaries = []
    for (benchmark, split, strategy), group in sorted(grouped.items()):
        evaluable = [row for row in group if row["evaluable"]]
        for budget in budgets:
            suffix = f"at_{budget}"
            counts = [int(row[f"candidate_units_{suffix}"]) for row in evaluable]
            summaries.append(
                {
                    "benchmark": benchmark,
                    "split": split,
                    "strategy": strategy,
                    "tag_budget": budget,
                    "candidate_unit": group[0]["candidate_unit"],
                    "queries": len(group),
                    "evaluable_queries": len(evaluable),
                    "non_evaluable_queries": len(group) - len(evaluable),
                    "any_gold_reached": _mean(
                        row[f"any_gold_reached_{suffix}"] for row in evaluable
                    ),
                    "all_gold_reached": _mean(
                        row[f"all_gold_reached_{suffix}"] for row in evaluable
                    ),
                    "mean_gold_recall": _mean(
                        row[f"gold_recall_{suffix}"] for row in evaluable
                    ),
                    "any_exact_evidence_note_reachable": _mean(
                        row[f"any_exact_evidence_note_reachable_{suffix}"]
                        for row in evaluable
                    ),
                    "all_exact_evidence_notes_reachable": _mean(
                        row[f"all_exact_evidence_notes_reachable_{suffix}"]
                        for row in evaluable
                    ),
                    "mean_exact_evidence_note_recall": _mean(
                        row[f"exact_evidence_note_recall_{suffix}"]
                        for row in evaluable
                    ),
                    "mean_candidate_units": _mean(counts),
                    "median_candidate_units": statistics.median(counts)
                    if counts
                    else None,
                    "p95_candidate_units": _percentile(counts, 0.95),
                    "mean_candidate_fraction": _mean(
                        row[f"candidate_fraction_{suffix}"] for row in evaluable
                    ),
                    "mean_removed_fraction": _mean(
                        row[f"removed_fraction_{suffix}"] for row in evaluable
                    ),
                    "zero_candidate_rate": _mean(
                        row[f"zero_candidates_{suffix}"] for row in evaluable
                    ),
                    "mean_first_gold_tag_rank": _mean(
                        row["first_gold_tag_rank"] for row in evaluable
                    ),
                    "mean_query_seconds": _mean(
                        row["elapsed_seconds"] for row in evaluable
                    ),
                }
            )
    return summaries


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    columns: list[str] = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _format(value: Any) -> str:
    if value is None or value == "":
        return "—"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _write_summary(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    columns = (
        "benchmark",
        "split",
        "strategy",
        "tag_budget",
        "evaluable_queries",
        "any_gold_reached",
        "all_gold_reached",
        "mean_gold_recall",
        "any_exact_evidence_note_reachable",
        "all_exact_evidence_notes_reachable",
        "mean_exact_evidence_note_recall",
        "mean_candidate_units",
        "p95_candidate_units",
        "mean_removed_fraction",
    )
    lines = [
        "# Query-to-tag matching",
        "",
        "Morphological normalization is fixed. No note-body matching or ranking is used.",
        "",
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    lines.extend(
        "| " + " | ".join(_format(row.get(column)) for column in columns) + " |"
        for row in rows
    )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_paired_coverage_changes(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
    *,
    budgets: Sequence[int],
) -> None:
    reference = {
        (row["benchmark"], row["split"], row["case_id"], row["query_id"]): row
        for row in rows
        if row["strategy"] == "full_path" and row["evaluable"]
    }
    changes = []
    for row in rows:
        if row["strategy"] == "full_path" or not row["evaluable"]:
            continue
        key = (row["benchmark"], row["split"], row["case_id"], row["query_id"])
        baseline = reference[key]
        for budget in budgets:
            suffix = f"at_{budget}"
            any_changed = (
                row[f"any_gold_reached_{suffix}"]
                != baseline[f"any_gold_reached_{suffix}"]
            )
            all_changed = (
                row[f"all_gold_reached_{suffix}"]
                != baseline[f"all_gold_reached_{suffix}"]
            )
            if not any_changed and not all_changed:
                continue
            changes.append(
                {
                    "benchmark": row["benchmark"],
                    "split": row["split"],
                    "strategy": row["strategy"],
                    "tag_budget": budget,
                    "case_id": row["case_id"],
                    "query_id": row["query_id"],
                    "question": row["question"],
                    "baseline_any_gold": baseline[f"any_gold_reached_{suffix}"],
                    "strategy_any_gold": row[f"any_gold_reached_{suffix}"],
                    "baseline_all_gold": baseline[f"all_gold_reached_{suffix}"],
                    "strategy_all_gold": row[f"all_gold_reached_{suffix}"],
                    "baseline_candidate_units": baseline[f"candidate_units_{suffix}"],
                    "strategy_candidate_units": row[f"candidate_units_{suffix}"],
                    "gold_unit_ids": row["gold_unit_ids"],
                    "strategy_retained_gold_ids": row[
                        f"retained_gold_unit_ids_{suffix}"
                    ],
                    "strategy_top_10_tags": row["top_10_tag_ids"],
                }
            )
    _write_csv(path, changes)


def _write_figure(
    output_dir: Path,
    summaries: Sequence[Mapping[str, Any]],
) -> str:
    benchmarks = list(BENCHMARKS)
    panel_width = 440
    width = panel_width * len(benchmarks)
    height = 470
    colors = {
        name: color
        for name, color in zip(
            STRATEGIES,
            (
                "#4C78A8", "#F58518", "#E45756", "#72B7B2", "#54A24B",
                "#EECA3B", "#B279A2", "#FF9DA6", "#9D755D", "#59A14F", "#AF7AA1",
                "#2F4B7C", "#D45087", "#665191", "#A05195",
            ),
        )
    }
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="20" y="24" font-family="sans-serif" font-size="16">Tag matching: gold survival versus candidate fraction</text>',
    ]
    for panel, benchmark in enumerate(benchmarks):
        left = panel * panel_width + 58
        top = 55
        plot_width = 330
        plot_height = 305
        bottom = top + plot_height
        elements.extend(
            [
                f'<line x1="{left}" y1="{bottom}" x2="{left + plot_width}" y2="{bottom}" stroke="#444"/>',
                f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" stroke="#444"/>',
                f'<text x="{left + plot_width / 2}" y="{height - 28}" text-anchor="middle" font-family="sans-serif" font-size="12">Mean candidate fraction</text>',
                f'<text x="{left + plot_width / 2}" y="{top - 12}" text-anchor="middle" font-family="sans-serif" font-size="14">{benchmark}</text>',
            ]
        )
        for tick in range(6):
            value = tick / 5
            x = left + value * plot_width
            y = bottom - value * plot_height
            elements.extend(
                [
                    f'<text x="{x:.1f}" y="{bottom + 16}" text-anchor="middle" font-family="sans-serif" font-size="9">{value:.1f}</text>',
                    f'<text x="{left - 7}" y="{y + 3:.1f}" text-anchor="end" font-family="sans-serif" font-size="9">{value:.1f}</text>',
                ]
            )
        for strategy in STRATEGIES:
            points = [
                row
                for row in summaries
                if row["benchmark"] == benchmark and row["strategy"] == strategy
            ]
            if not points:
                continue
            points.sort(key=lambda row: row["tag_budget"])
            coords = [
                (
                    left + min(1.0, float(row["mean_candidate_fraction"] or 0)) * plot_width,
                    bottom - min(1.0, float(row["any_gold_reached"] or 0)) * plot_height,
                )
                for row in points
            ]
            elements.append(
                f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in coords)}" fill="none" stroke="{colors[strategy]}" stroke-width="1.5" opacity="0.8"/>'
            )
            for x, y in coords:
                elements.append(
                    f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.5" fill="{colors[strategy]}"/>'
                )
        legend_x = left
        legend_y = bottom + 42
        for index, strategy in enumerate(STRATEGIES):
            column = index % 3
            row_index = index // 3
            x = legend_x + column * 112
            y = legend_y + row_index * 14
            elements.extend(
                [
                    f'<line x1="{x}" y1="{y}" x2="{x + 10}" y2="{y}" stroke="{colors[strategy]}" stroke-width="2"/>',
                    f'<text x="{x + 13}" y="{y + 3}" font-family="sans-serif" font-size="7">{strategy}</text>',
                ]
            )
    elements.append("</svg>")
    figures = output_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    path = figures / "tag_budget_coverage_vs_candidates.svg"
    path.write_text("\n".join(elements) + "\n", encoding="utf-8")
    return str(path)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark", action="append", choices=BENCHMARKS,
        help="Repeat to select benchmarks; defaults to all three.",
    )
    parser.add_argument(
        "--strategy", action="append", choices=tuple(STRATEGIES),
        help="Repeat to select strategies; defaults to the complete sweep.",
    )
    parser.add_argument("--tag-budget", type=int, action="append")
    parser.add_argument("--ingestion-model", choices=INGESTION_MODELS, default=DEFAULT_INGESTION_MODEL)
    parser.add_argument("--corpus-version", default=DEFAULT_CORPUS_VERSION)
    parser.add_argument("--corpus-root", type=Path)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--candidate-unit", choices=("note", "session"), default="note"
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--query-limit", type=int)
    parser.add_argument(
        "--smoke", action="store_true",
        help="Run one case and at most five queries per benchmark condition.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    budgets = tuple(sorted(set(args.tag_budget or DEFAULT_BUDGETS)))
    if not budgets or any(budget < 1 for budget in budgets):
        raise SystemExit("--tag-budget values must be positive")
    if args.limit is not None and args.limit < 1:
        raise SystemExit("--limit must be positive")
    if args.query_limit is not None and args.query_limit < 1:
        raise SystemExit("--query-limit must be positive")

    benchmarks = tuple(args.benchmark or BENCHMARKS)
    strategies = tuple(
        STRATEGIES[name] for name in (args.strategy or tuple(STRATEGIES))
    )
    case_limit = 1 if args.smoke else args.limit
    query_limit = 5 if args.smoke else args.query_limit
    catalog = _catalog(args.corpus_version, args.corpus_root, args.ingestion_model)
    rows: list[dict[str, Any]] = []
    identities: dict[str, Any] = {}
    for benchmark in benchmarks:
        splits: tuple[str | None, ...] = ATANT_SPLITS if benchmark == "atant" else (None,)
        case_dirs: list[Path] = []
        for split in splits:
            condition_rows, loaded = run_condition(
                benchmark=benchmark,
                split=split,
                paths=catalog[benchmark],
                strategies=strategies,
                budgets=budgets,
                case_limit=case_limit,
                query_limit=query_limit,
                candidate_unit=args.candidate_unit,
            )
            rows.extend(condition_rows)
            case_dirs.extend(loaded.case_dirs.values())
            print(
                f"completed {benchmark}:{split or 'all'} "
                f"queries={len(condition_rows) // len(strategies)}",
                flush=True,
            )
        identities[benchmark] = _manifest_identity(case_dirs)

    rows.sort(
        key=lambda row: (
            row["benchmark"], row["split"], row["strategy"],
            row["case_id"], row["query_id"],
        )
    )
    for row in rows:
        row["ingestion_model"] = args.ingestion_model
    summaries = summarize(rows, budgets=budgets)
    for row in summaries:
        row["ingestion_model"] = args.ingestion_model
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "summary.csv", summaries)
    _write_csv(output_dir / "per_query.csv", rows)
    _write_summary(output_dir / "summary.md", summaries)
    _write_paired_coverage_changes(
        output_dir / "paired_coverage_changes.csv", rows, budgets=budgets
    )
    figure = _write_figure(output_dir, summaries)

    implementation = Path(__file__).resolve()
    run_manifest = {
        "status": "smoke" if args.smoke else "complete",
        "experiment": "taggraph_query_to_tag_matching_v1",
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_head(),
        "implementation_sha256": _sha256(implementation),
        "dependency_sha256": {
            "query_normalization.py": _sha256(
                ROOT / "src/evaluations/tag_graph/retrieval/experiments/query_normalization.py"
            ),
            "tag_candidates.py": _sha256(
                ROOT / "src/methods/tag_graph/retrieval/tag_candidates.py"
            ),
            "features.py": _sha256(
                ROOT / "src/methods/tag_graph/retrieval/features.py"
            ),
            "retrieval_tag_matching.py": _sha256(
                ROOT / "src/methods/tag_graph/retrieval/tag_matching.py"
            ),
            "token_comparison.py": _sha256(
                ROOT / "src/methods/tag_graph/token_comparison.py"
            ),
        },
        "corpus_version": args.corpus_version,
        "ingestion_model": args.ingestion_model,
        "candidate_unit": args.candidate_unit,
        "benchmarks": benchmarks,
        "strategies": [strategy.name for strategy in strategies],
        "tag_budgets": budgets,
        "normalization": "morphological",
        "body_matching": False,
        "post_selection_hierarchy_expansion": False,
        "ranking": False,
        "semantic_condition": (
            "bounded WordNet synonym expansion, evaluated alone and fused "
            "with literal matching by reciprocal rank"
        ),
        "dense_embedding_condition": None,
        "dense_embedding_reason": "no pinned local embedding model or numerical runtime",
        "case_limit": case_limit,
        "query_limit": query_limit,
        "queries": len(rows) // len(strategies),
        "rows": len(rows),
        "figure": figure,
        "datasets": {
            benchmark: {
                "path": str(catalog[benchmark].dataset),
                "sha256": _sha256(catalog[benchmark].dataset),
                "corpus": str(catalog[benchmark].corpus),
                "identity": identities[benchmark],
            }
            for benchmark in benchmarks
        },
        "summary": summaries,
    }
    (output_dir / "run.json").write_text(
        json.dumps(run_manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {output_dir}", flush=True)


if __name__ == "__main__":
    main()
