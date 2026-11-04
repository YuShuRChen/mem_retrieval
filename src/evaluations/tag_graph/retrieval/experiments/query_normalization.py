"""Measure how conservative query normalization changes tag-only filtering.

The experiment deliberately stops before hierarchy expansion and ranking.
Candidate granularity is explicit and defaults to generated notes. Gold
annotations are used only after candidate generation to score survival.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
import subprocess
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from src.benchmarks.contracts import BenchmarkCase, BenchmarkQuery, RetrievedNote
from src.evaluations.evaluation.note_index import build_note_source_index
from src.evaluations.evaluation.protocols import RawRetrievedItem
from src.evaluations.evaluation.runner import materialize_retrieved_note
from src.evaluations.tag_graph.retrieval.experiments.baselines import (
    ATANT_SPLITS,
    BENCHMARKS,
    DEFAULT_INGESTION_MODEL,
    INGESTION_MODELS,
    NOTE_IDENTITY_VERSIONS,
    BenchmarkPaths,
    LoadedCondition,
    _catalog,
    _load_condition,
    _note_paths,
)
from src.evaluations.tag_graph.retrieval.experiments.source_coverage import (
    _tokens_cover,
)
from src.methods.tag_graph.canonical import TAG_PATTERN
from src.methods.tag_graph.retrieval.tag_matching import (
    TAG_NORMALIZATION_CONFIGS,
    TagNormalizationConfig,
    match_tagged_units,
)


ROOT = Path(__file__).resolve().parents[5]
DEFAULT_CORPUS_VERSION = "main"
DEFAULT_OUTPUT_DIR = (
    ROOT
    / "artifacts/evaluation_results/relation_hierarchy_v1/experiments/query_normalization"
)
MANUAL_ATANT_GOLD_ALIASES: Mapping[str, tuple[str, ...]] = {
    # Confirmed during Experiment 1: the marker uses the acronym while the
    # note writes out the full phrase.
    "225_q5": ("hormone replacement therapy",),
}


@dataclass(frozen=True)
class CandidateUnit:
    unit_id: str
    tag_text: str
    notes: tuple[RetrievedNote, ...]


@dataclass(frozen=True)
class LoadedCaseUnits:
    units: tuple[CandidateUnit, ...]
    source_ids: frozenset[str]
    indexed_session_ids: frozenset[str]
    interaction_ids: frozenset[str] = frozenset()
    candidate_by_interaction_id: Mapping[str, str] = field(default_factory=dict)
    candidate_unit: str = "session"


@dataclass(frozen=True)
class GoldEvidence:
    """Exact note labels and the candidate units that make them reachable."""

    candidate_units: frozenset[str]
    exact_note_ids: frozenset[str]
    candidate_by_exact_note_id: Mapping[str, str]
    status: str
    details: tuple[str, ...]
    basis: str


def _header_tag_text(note_text: str) -> str:
    first_line = note_text.partition("\n")[0]
    paths = [
        match.group(2)
        for match in TAG_PATTERN.finditer(first_line)
        if match.group(2) != "n/a"
    ]
    return " ".join(paths).replace("/", " ").replace("_", " ")


def _load_case_units(
    *,
    condition: LoadedCondition,
    case: BenchmarkCase,
    candidate_unit: str = "session",
) -> LoadedCaseUnits:
    if candidate_unit not in {"note", "session"}:
        raise ValueError("candidate_unit must be 'note' or 'session'")
    case_dir = condition.case_dirs[case.case_id]
    source_index = build_note_source_index(
        case,
        note_identity_version=NOTE_IDENTITY_VERSIONS[condition.benchmark],
    )
    notes = tuple(
        materialize_retrieved_note(
            RawRetrievedItem(filename=path.name, path=path, score=0.0),
            case_dir=case_dir,
            source_index=source_index,
            rank=rank,
        )
        for rank, path in enumerate(_note_paths(case_dir), start=1)
    )
    source_ids = frozenset(interaction.source_id for interaction in case.interactions)
    interaction_ids = frozenset(
        interaction.interaction_id for interaction in case.interactions
    )

    if condition.benchmark == "atant" or candidate_unit == "note":
        units = tuple(
            CandidateUnit(
                unit_id=note.filename,
                tag_text=_header_tag_text(note.text),
                notes=(note,),
            )
            for note in notes
        )
        by_interaction: dict[str, str] = {}
        for note in notes:
            interaction_id = note.metadata.get("interaction_id")
            if not isinstance(interaction_id, str):
                continue
            previous = by_interaction.setdefault(interaction_id, note.filename)
            if previous != note.filename:
                raise ValueError(
                    f"Multiple generated notes map to interaction {interaction_id}"
                )
        return LoadedCaseUnits(
            units=units,
            source_ids=source_ids,
            indexed_session_ids=frozenset(
                str(note.metadata["session_id"])
                for note in notes
                if note.metadata.get("session_id") is not None
            ),
            interaction_ids=interaction_ids,
            candidate_by_interaction_id=by_interaction,
            candidate_unit="note",
        )

    grouped: dict[str, list[RetrievedNote]] = defaultdict(list)
    for note in notes:
        session_id = note.metadata.get("session_id")
        if session_id is None:
            raise ValueError(
                f"Cannot map indexed note {note.filename} to a source session"
            )
        grouped[str(session_id)].append(note)
    units = tuple(
        CandidateUnit(
            unit_id=session_id,
            tag_text=" ".join(_header_tag_text(note.text) for note in session_notes),
            notes=tuple(session_notes),
        )
        for session_id, session_notes in sorted(grouped.items())
    )
    return LoadedCaseUnits(
        units=units,
        source_ids=source_ids,
        indexed_session_ids=frozenset(grouped),
        interaction_ids=interaction_ids,
        candidate_by_interaction_id={
            str(note.metadata["interaction_id"]): unit.unit_id
            for unit in units
            for note in unit.notes
            if isinstance(note.metadata.get("interaction_id"), str)
        },
        candidate_unit="session",
    )


def _atant_gold_units(
    query: BenchmarkQuery,
    units: Sequence[CandidateUnit],
    adapter: Any,
) -> tuple[frozenset[str], str]:
    strict = frozenset(
        unit.unit_id
        for unit in units
        if adapter.is_relevant(query, unit.notes[0])
    )
    if strict:
        return strict, "strict_markers"

    normalized_markers = frozenset(
        unit.unit_id
        for unit in units
        if _tokens_cover(query.relevance.expected_substrings, unit.notes[0].text)
    )
    if normalized_markers:
        return normalized_markers, "normalized_markers"

    normalized_answer = frozenset(
        unit.unit_id
        for unit in units
        if _tokens_cover((query.gold_answer,), unit.notes[0].text)
    )
    if normalized_answer:
        return normalized_answer, "normalized_answer"

    aliases = MANUAL_ATANT_GOLD_ALIASES.get(query.query_id, ())
    manual = frozenset(
        unit.unit_id
        for unit in units
        if aliases and _tokens_cover(aliases, unit.notes[0].text)
    )
    return manual, "reviewed_alias" if manual else "unresolved"


def _gold_evidence(
    *,
    benchmark: str,
    query: BenchmarkQuery,
    loaded: LoadedCaseUnits,
    adapter: Any,
) -> GoldEvidence:
    if benchmark == "atant":
        gold, basis = _atant_gold_units(query, loaded.units, adapter)
        return GoldEvidence(
            candidate_units=gold,
            exact_note_ids=gold,
            candidate_by_exact_note_id={note_id: note_id for note_id in gold},
            status="evaluable" if gold else "unresolved_gold_note",
            details=(basis,),
            basis=basis,
        )

    source_evidence_ids = frozenset(
        str(value)
        for value in query.relevance.evidence_ids
        if str(value)
    )
    basis = "dialogue_turn_id" if benchmark == "locomo" else "message_has_answer"
    if not source_evidence_ids:
        return GoldEvidence(
            candidate_units=frozenset(),
            exact_note_ids=frozenset(),
            candidate_by_exact_note_id={},
            status=(
                "no_positive_message_label"
                if benchmark.startswith("longmemeval")
                else "no_gold_annotation"
            ),
            details=(),
            basis=basis,
        )

    invalid = tuple(sorted(source_evidence_ids - loaded.interaction_ids))
    if invalid:
        return GoldEvidence(
            candidate_units=frozenset(),
            exact_note_ids=source_evidence_ids,
            candidate_by_exact_note_id={},
            status="invalid_gold_source_id",
            details=invalid,
            basis=basis,
        )
    missing = tuple(
        sorted(source_evidence_ids - loaded.candidate_by_interaction_id.keys())
    )
    if missing:
        return GoldEvidence(
            candidate_units=frozenset(),
            exact_note_ids=source_evidence_ids,
            candidate_by_exact_note_id={},
            status="gold_note_not_indexed",
            details=missing,
            basis=basis,
        )
    source_mapping = {
        evidence_id: loaded.candidate_by_interaction_id[evidence_id]
        for evidence_id in source_evidence_ids
    }
    candidate_units = frozenset(source_mapping.values())
    indexed_units = frozenset(unit.unit_id for unit in loaded.units)
    missing_units = tuple(sorted(candidate_units - indexed_units))
    if missing_units:
        return GoldEvidence(
            candidate_units=frozenset(),
            exact_note_ids=source_evidence_ids,
            candidate_by_exact_note_id=source_mapping,
            status=f"gold_{loaded.candidate_unit}_not_indexed",
            details=missing_units,
            basis=basis,
        )
    if loaded.candidate_unit == "note":
        exact_note_ids = candidate_units
        mapping = {note_id: note_id for note_id in exact_note_ids}
    else:
        exact_note_ids = source_evidence_ids
        mapping = source_mapping
    return GoldEvidence(
        candidate_units=candidate_units,
        exact_note_ids=exact_note_ids,
        candidate_by_exact_note_id=mapping,
        status="evaluable",
        details=(),
        basis=basis,
    )


def _gold_units(
    *,
    benchmark: str,
    query: BenchmarkQuery,
    loaded: LoadedCaseUnits,
    adapter: Any,
) -> tuple[frozenset[str], str, tuple[str, ...]]:
    """Compatibility view used by later session-candidate experiments."""
    evidence = _gold_evidence(
        benchmark=benchmark,
        query=query,
        loaded=loaded,
        adapter=adapter,
    )
    return evidence.candidate_units, evidence.status, evidence.details


def _pipe(values: Iterable[str]) -> str:
    return "|".join(sorted(set(values)))


def _evaluate_query(
    *,
    benchmark: str,
    split: str,
    case: BenchmarkCase,
    query: BenchmarkQuery,
    loaded: LoadedCaseUnits,
    adapter: Any,
    normalization: TagNormalizationConfig,
    min_overlap: int,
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
    candidates, matches = match_tagged_units(
        query.question,
        loaded.units,
        config=normalization,
        min_overlap=min_overlap,
    )
    elapsed = time.perf_counter() - started
    retained_gold = gold & candidates
    retained_exact_notes = frozenset(
        note_id
        for note_id, candidate_id in evidence.candidate_by_exact_note_id.items()
        if candidate_id in candidates
    )
    evaluable = status == "evaluable"
    total_units = len(loaded.units)
    candidate_count = len(candidates)
    return {
        "benchmark": benchmark,
        "split": split,
        "normalization": normalization.name,
        "candidate_unit": loaded.candidate_unit,
        "case_id": case.case_id,
        "query_id": query.query_id,
        "question_type": query.question_type,
        "question": query.question,
        "annotation_status": status,
        "annotation_details": _pipe(details),
        "gold_basis": evidence.basis,
        "evaluable": evaluable,
        "total_units": total_units,
        "candidate_units": candidate_count,
        "candidate_fraction": candidate_count / total_units if total_units else None,
        "removed_fraction": (
            1.0 - candidate_count / total_units if total_units else None
        ),
        "zero_candidates": candidate_count == 0,
        "gold_units": len(gold) if evaluable else None,
        "retained_gold_units": len(retained_gold) if evaluable else None,
        "any_gold_retained": bool(retained_gold) if evaluable else None,
        "all_gold_retained": gold <= candidates if evaluable else None,
        "gold_recall": len(retained_gold) / len(gold) if evaluable and gold else None,
        "gold_unit_ids": _pipe(gold),
        "retained_gold_unit_ids": _pipe(retained_gold),
        "candidate_unit_ids": _pipe(candidates),
        "exact_evidence_notes": len(evidence.exact_note_ids) if evaluable else None,
        "reachable_exact_evidence_notes": (
            len(retained_exact_notes) if evaluable else None
        ),
        "any_exact_evidence_note_reachable": (
            bool(retained_exact_notes) if evaluable else None
        ),
        "all_exact_evidence_notes_reachable": (
            evidence.exact_note_ids <= retained_exact_notes if evaluable else None
        ),
        "exact_evidence_note_recall": (
            len(retained_exact_notes) / len(evidence.exact_note_ids)
            if evaluable and evidence.exact_note_ids else None
        ),
        "exact_evidence_note_ids": _pipe(evidence.exact_note_ids),
        "reachable_exact_evidence_note_ids": _pipe(retained_exact_notes),
        "matched_query_terms": _pipe(
            term for unit_matches in matches.values() for term in unit_matches
        ),
        "elapsed_seconds": elapsed,
    }


def run_condition(
    *,
    benchmark: str,
    split: str | None,
    paths: BenchmarkPaths,
    normalizations: Sequence[TagNormalizationConfig],
    case_limit: int | None,
    query_limit: int | None,
    min_overlap: int,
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
        for query in condition.queries_by_case.get(case.case_id, ()):
            for normalization in normalizations:
                rows.append(
                    _evaluate_query(
                        benchmark=benchmark,
                        split=split or "all",
                        case=case,
                        query=query,
                        loaded=loaded,
                        adapter=condition.adapter,
                        normalization=normalization,
                        min_overlap=min_overlap,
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


def summarize(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    exact_by_query = {
        (row["benchmark"], row["split"], row["case_id"], row["query_id"]): row
        for row in rows
        if row["normalization"] == "exact"
    }
    grouped: dict[tuple[str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["benchmark"], row["split"], row["normalization"])].append(row)
    summaries = []
    for (benchmark, split, normalization), group in sorted(grouped.items()):
        evaluable = [row for row in group if row["evaluable"]]
        counts = [int(row["candidate_units"]) for row in evaluable]
        paired = []
        for row in evaluable:
            key = (benchmark, split, row["case_id"], row["query_id"])
            if key in exact_by_query:
                paired.append((row, exact_by_query[key]))
        summaries.append(
            {
                "benchmark": benchmark,
                "split": split,
                "normalization": normalization,
                "candidate_unit": group[0]["candidate_unit"],
                "queries": len(group),
                "evaluable_queries": len(evaluable),
                "non_evaluable_queries": len(group) - len(evaluable),
                "any_gold_retained": _mean(
                    row["any_gold_retained"] for row in evaluable
                ),
                "all_gold_retained": _mean(
                    row["all_gold_retained"] for row in evaluable
                ),
                "mean_gold_recall": _mean(row["gold_recall"] for row in evaluable),
                "any_exact_evidence_note_reachable": _mean(
                    row["any_exact_evidence_note_reachable"] for row in evaluable
                ),
                "all_exact_evidence_notes_reachable": _mean(
                    row["all_exact_evidence_notes_reachable"] for row in evaluable
                ),
                "mean_exact_evidence_note_recall": _mean(
                    row["exact_evidence_note_recall"] for row in evaluable
                ),
                "mean_candidate_units": _mean(counts),
                "median_candidate_units": statistics.median(counts) if counts else None,
                "p95_candidate_units": _percentile(counts, 0.95),
                "mean_candidate_fraction": _mean(
                    row["candidate_fraction"] for row in evaluable
                ),
                "mean_removed_fraction": _mean(
                    row["removed_fraction"] for row in evaluable
                ),
                "zero_candidate_rate": _mean(
                    row["zero_candidates"] for row in evaluable
                ),
                "any_gold_gained_vs_exact": sum(
                    bool(row["any_gold_retained"])
                    and not bool(reference["any_gold_retained"])
                    for row, reference in paired
                ),
                "any_gold_lost_vs_exact": sum(
                    not bool(row["any_gold_retained"])
                    and bool(reference["any_gold_retained"])
                    for row, reference in paired
                ),
                "all_gold_gained_vs_exact": sum(
                    bool(row["all_gold_retained"])
                    and not bool(reference["all_gold_retained"])
                    for row, reference in paired
                ),
                "all_gold_lost_vs_exact": sum(
                    not bool(row["all_gold_retained"])
                    and bool(reference["all_gold_retained"])
                    for row, reference in paired
                ),
                "mean_added_candidates_vs_exact": _mean(
                    int(row["candidate_units"])
                    - int(reference["candidate_units"])
                    for row, reference in paired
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


def _write_summary(path: Path, summaries: Sequence[Mapping[str, Any]]) -> None:
    columns = (
        "benchmark",
        "split",
        "normalization",
        "evaluable_queries",
        "any_gold_retained",
        "all_gold_retained",
        "mean_gold_recall",
        "any_exact_evidence_note_reachable",
        "all_exact_evidence_notes_reachable",
        "mean_exact_evidence_note_recall",
        "mean_candidate_units",
        "p95_candidate_units",
        "mean_removed_fraction",
        "any_gold_gained_vs_exact",
        "all_gold_gained_vs_exact",
    )
    lines = [
        "# Query-normalization ablation",
        "",
        "Tag-only candidates; no hierarchy expansion and no ranking.",
        "",
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    lines.extend(
        "| " + " | ".join(_format(row.get(column)) for column in columns) + " |"
        for row in summaries
    )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_paired_changes(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
) -> None:
    exact = {
        (row["benchmark"], row["split"], row["case_id"], row["query_id"]): row
        for row in rows
        if row["normalization"] == "exact" and row["evaluable"]
    }
    changes = []
    for row in rows:
        if row["normalization"] == "exact" or not row["evaluable"]:
            continue
        key = (row["benchmark"], row["split"], row["case_id"], row["query_id"])
        if key not in exact:
            continue
        reference = exact[key]
        candidate_delta = int(row["candidate_units"]) - int(reference["candidate_units"])
        any_changed = row["any_gold_retained"] != reference["any_gold_retained"]
        all_changed = row["all_gold_retained"] != reference["all_gold_retained"]
        if not any_changed and not all_changed and candidate_delta == 0:
            continue
        changes.append(
            {
                "benchmark": row["benchmark"],
                "split": row["split"],
                "normalization": row["normalization"],
                "case_id": row["case_id"],
                "query_id": row["query_id"],
                "question": row["question"],
                "exact_any_gold_retained": reference["any_gold_retained"],
                "condition_any_gold_retained": row["any_gold_retained"],
                "exact_all_gold_retained": reference["all_gold_retained"],
                "condition_all_gold_retained": row["all_gold_retained"],
                "exact_candidate_units": reference["candidate_units"],
                "condition_candidate_units": row["candidate_units"],
                "candidate_delta": candidate_delta,
                "exact_retained_gold_unit_ids": reference["retained_gold_unit_ids"],
                "condition_retained_gold_unit_ids": row["retained_gold_unit_ids"],
                "condition_matched_query_terms": row["matched_query_terms"],
            }
        )
    _write_csv(path, changes)


def _write_figure(
    output_dir: Path,
    rows: Sequence[Mapping[str, Any]],
) -> str | None:
    aggregate: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["evaluable"]:
            aggregate[(row["benchmark"], row["normalization"])].append(row)
    benchmarks = [
        benchmark
        for benchmark in BENCHMARKS
        if any(key[0] == benchmark for key in aggregate)
    ]

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        figures = output_dir / "figures"
        figures.mkdir(parents=True, exist_ok=True)
        path = figures / "gold_survival_vs_candidate_fraction.svg"
        panel_width = 430
        width = panel_width * len(benchmarks)
        height = 430
        colors = {
            name: color
            for name, color in zip(
                TAG_NORMALIZATION_CONFIGS,
                ("#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2", "#B279A2"),
            )
        }
        elements = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
            '<rect width="100%" height="100%" fill="white"/>',
            '<text x="20" y="24" font-family="sans-serif" font-size="16">Query normalization: gold survival versus tag-only candidate size</text>',
        ]
        for panel, benchmark in enumerate(benchmarks):
            left = panel * panel_width + 55
            top = 55
            plot_width = 335
            plot_height = 295
            bottom = top + plot_height
            elements.extend(
                [
                    f'<line x1="{left}" y1="{bottom}" x2="{left + plot_width}" y2="{bottom}" stroke="#444"/>',
                    f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" stroke="#444"/>',
                    f'<text x="{left + plot_width / 2}" y="{height - 25}" text-anchor="middle" font-family="sans-serif" font-size="12">Mean candidate fraction</text>',
                    f'<text x="{left + plot_width / 2}" y="{top - 12}" text-anchor="middle" font-family="sans-serif" font-size="14">{benchmark}</text>',
                ]
            )
            for tick in range(6):
                value = tick / 5
                x = left + value * plot_width
                y = bottom - value * plot_height
                elements.extend(
                    [
                        f'<line x1="{x:.1f}" y1="{bottom}" x2="{x:.1f}" y2="{bottom + 4}" stroke="#444"/>',
                        f'<text x="{x:.1f}" y="{bottom + 17}" text-anchor="middle" font-family="sans-serif" font-size="9">{value:.1f}</text>',
                        f'<line x1="{left - 4}" y1="{y:.1f}" x2="{left}" y2="{y:.1f}" stroke="#444"/>',
                        f'<text x="{left - 7}" y="{y + 3:.1f}" text-anchor="end" font-family="sans-serif" font-size="9">{value:.1f}</text>',
                    ]
                )
            for index, name in enumerate(TAG_NORMALIZATION_CONFIGS):
                group = aggregate.get((benchmark, name), [])
                if not group:
                    continue
                candidate_fraction = _mean(row["candidate_fraction"] for row in group) or 0.0
                survival = _mean(row["any_gold_retained"] for row in group) or 0.0
                x = left + min(1.0, candidate_fraction) * plot_width
                y = bottom - min(1.0, survival) * plot_height
                offset_y = -7 if index % 2 == 0 else 13
                elements.extend(
                    [
                        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{colors[name]}"/>',
                        f'<text x="{x + 7:.1f}" y="{y + offset_y:.1f}" font-family="sans-serif" font-size="8" fill="{colors[name]}">{name}</text>',
                    ]
                )
        elements.append("</svg>")
        path.write_text("\n".join(elements) + "\n", encoding="utf-8")
        return str(path)

    figure, axes = plt.subplots(1, len(benchmarks), figsize=(5 * len(benchmarks), 4.2), squeeze=False)
    for axis, benchmark in zip(axes[0], benchmarks):
        for name in TAG_NORMALIZATION_CONFIGS:
            group = aggregate.get((benchmark, name), [])
            if not group:
                continue
            x = _mean(row["candidate_fraction"] for row in group)
            y = _mean(row["any_gold_retained"] for row in group)
            axis.scatter(x, y, s=55)
            axis.annotate(name, (x, y), xytext=(4, 4), textcoords="offset points", fontsize=8)
        axis.set_title(benchmark)
        axis.set_xlabel("Mean candidate fraction")
        axis.set_ylabel("At least one gold retained")
        axis.set_xlim(left=0)
        axis.set_ylim(0, 1.03)
        axis.grid(alpha=0.25)
    figure.suptitle("Query normalization: coverage versus tag-only candidate size")
    figure.tight_layout()
    figures = output_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    path = figures / "gold_survival_vs_candidate_fraction.png"
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return str(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_head() -> str | None:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return completed.stdout.strip() if completed.returncode == 0 else None


def _manifest_identity(case_dirs: Iterable[Path]) -> Mapping[str, Any]:
    identities = set()
    for case_dir in case_dirs:
        path = case_dir / "ingestion_manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        identity = {
            key: manifest.get(key)
            for key in (
                "pipeline_version",
                "model",
                "provider",
                "config_fingerprint",
                "note_identity_version",
            )
        }
        identity["prompt_hashes"] = manifest.get("prompt_hashes")
        identity["policy_versions"] = manifest.get("policy_versions")
        identities.add(json.dumps(identity, sort_keys=True))
    if len(identities) != 1:
        raise ValueError(f"Mixed corpus identities: {len(identities)} found")
    return json.loads(next(iter(identities)))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark",
        action="append",
        choices=BENCHMARKS,
        help="Repeat to select benchmarks; defaults to all three.",
    )
    parser.add_argument(
        "--normalization",
        action="append",
        choices=tuple(TAG_NORMALIZATION_CONFIGS),
        help="Repeat to select conditions; defaults to the complete sweep.",
    )
    parser.add_argument("--ingestion-model", choices=INGESTION_MODELS, default=DEFAULT_INGESTION_MODEL)
    parser.add_argument("--corpus-version", default=DEFAULT_CORPUS_VERSION)
    parser.add_argument("--corpus-root", type=Path)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--candidate-unit", choices=("note", "session"), default="note"
    )
    parser.add_argument("--min-overlap", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--query-limit", type=int)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run one case and at most five queries per benchmark condition.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.min_overlap < 1:
        raise SystemExit("--min-overlap must be positive")
    if args.limit is not None and args.limit < 1:
        raise SystemExit("--limit must be positive")
    if args.query_limit is not None and args.query_limit < 1:
        raise SystemExit("--query-limit must be positive")

    benchmarks = tuple(args.benchmark or BENCHMARKS)
    normalizations = tuple(
        TAG_NORMALIZATION_CONFIGS[name]
        for name in (
            args.normalization or tuple(TAG_NORMALIZATION_CONFIGS)
        )
    )
    case_limit = 1 if args.smoke else args.limit
    query_limit = 5 if args.smoke else args.query_limit
    catalog = _catalog(args.corpus_version, args.corpus_root, args.ingestion_model)
    rows: list[dict[str, Any]] = []
    identities: dict[str, Any] = {}
    for benchmark in benchmarks:
        splits: tuple[str | None, ...] = ATANT_SPLITS if benchmark == "atant" else (None,)
        benchmark_case_dirs: list[Path] = []
        for split in splits:
            condition_rows, loaded = run_condition(
                benchmark=benchmark,
                split=split,
                paths=catalog[benchmark],
                normalizations=normalizations,
                case_limit=case_limit,
                query_limit=query_limit,
                min_overlap=args.min_overlap,
                candidate_unit=args.candidate_unit,
            )
            rows.extend(condition_rows)
            benchmark_case_dirs.extend(loaded.case_dirs.values())
            print(
                f"completed {benchmark}:{split or 'all'} "
                f"queries={len(condition_rows) // len(normalizations)}",
                flush=True,
            )
        identities[benchmark] = _manifest_identity(benchmark_case_dirs)

    rows.sort(
        key=lambda row: (
            row["benchmark"],
            row["split"],
            row["normalization"],
            row["case_id"],
            row["query_id"],
        )
    )
    for row in rows:
        row["ingestion_model"] = args.ingestion_model
    summaries = summarize(rows)
    for row in summaries:
        row["ingestion_model"] = args.ingestion_model
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "summary.csv", summaries)
    _write_csv(output_dir / "per_query.csv", rows)
    _write_summary(output_dir / "summary.md", summaries)
    _write_paired_changes(output_dir / "paired_changes.csv", rows)
    figure = _write_figure(output_dir, rows)

    run_manifest = {
        "status": "smoke" if args.smoke else "complete",
        "experiment": "taggraph_query_normalization_v1",
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_head(),
        "implementation_sha256": _sha256(Path(__file__).resolve()),
        "dependency_sha256": {
            "retrieval_tag_matching.py": _sha256(
                ROOT / "src/methods/tag_graph/retrieval/tag_matching.py"
            ),
            "token_comparison.py": _sha256(
                ROOT / "src/methods/tag_graph/token_comparison.py"
            ),
            "note_index.py": _sha256(
                ROOT / "src/evaluations/evaluation/note_index.py"
            ),
            "source_coverage.py": _sha256(
                ROOT
                / "src/evaluations/tag_graph/retrieval/experiments/source_coverage.py"
            ),
            "baselines.py": _sha256(
                ROOT / "src/evaluations/tag_graph/retrieval/experiments/baselines.py"
            ),
        },
        "corpus_version": args.corpus_version,
        "ingestion_model": args.ingestion_model,
        "benchmarks": benchmarks,
        "normalizations": [condition.name for condition in normalizations],
        "candidate_channel": "tags_only",
        "candidate_unit": args.candidate_unit,
        "hierarchy_expansion": False,
        "ranking": False,
        "min_overlap": args.min_overlap,
        "case_limit": case_limit,
        "query_limit": query_limit,
        "queries": len(rows) // len(normalizations),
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
