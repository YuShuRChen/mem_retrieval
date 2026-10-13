"""Utilities for comparing and combining complete TagGraph rankers."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Iterable, Mapping, Sequence


def aggregate_file_scores(
    file_scores: Mapping[str | Path, float],
    unit_files: Mapping[str, Sequence[str | Path]],
    *,
    reducer: str = "max",
) -> dict[str, float]:
    """Aggregate file-level retrieval scores into benchmark retrieval units.

    ATANT units contain one note. Session-based benchmarks may contain several
    notes per unit. ``max`` prevents sessions with more notes from receiving a
    score advantage solely because of their size.
    """
    if reducer not in {"max", "sum"}:
        raise ValueError(f"Unsupported file-score reducer: {reducer}")
    by_name = {Path(path).name: float(score) for path, score in file_scores.items()}
    output = {}
    for unit_id, paths in unit_files.items():
        values = [by_name.get(Path(path).name, 0.0) for path in paths]
        output[unit_id] = (
            sum(values) if reducer == "sum" else max(values, default=0.0)
        )
    return output


def normalize_score_map(scores: Mapping[str, float]) -> dict[str, float]:
    """Scale finite nonnegative scores to [0, 1] without changing order."""
    maximum = max(scores.values(), default=0.0)
    if maximum <= 0:
        return {unit_id: 0.0 for unit_id in scores}
    return {unit_id: max(0.0, score) / maximum for unit_id, score in scores.items()}


def weighted_score_fusion(
    primary: Mapping[str, float],
    secondary: Mapping[str, float],
    *,
    secondary_weight: float,
) -> dict[str, float]:
    """Fuse two full-case score maps after independent max normalization."""
    if not 0.0 <= secondary_weight <= 1.0:
        raise ValueError("secondary_weight must be between zero and one")
    if primary.keys() != secondary.keys():
        raise ValueError("Score maps must cover the same retrieval units")
    left = normalize_score_map(primary)
    right = normalize_score_map(secondary)
    return {
        unit_id: (
            (1.0 - secondary_weight) * left[unit_id]
            + secondary_weight * right[unit_id]
        )
        for unit_id in left
    }


def reciprocal_rank_fusion(
    score_maps: Sequence[Mapping[str, float]],
    *,
    rank_constant: int = 60,
) -> dict[str, float]:
    """Combine complete rankings without assuming comparable score scales."""
    if not score_maps:
        return {}
    if rank_constant < 0:
        raise ValueError("rank_constant must be nonnegative")
    unit_ids = score_maps[0].keys()
    if any(scores.keys() != unit_ids for scores in score_maps[1:]):
        raise ValueError("Score maps must cover the same retrieval units")
    fused: defaultdict[str, float] = defaultdict(float)
    for scores in score_maps:
        ordered = sorted(scores, key=lambda unit_id: (-scores[unit_id], unit_id))
        for rank, unit_id in enumerate(ordered, start=1):
            fused[unit_id] += 1.0 / (rank_constant + rank)
    return dict(fused)


def positive_candidates(scores: Mapping[str, float]) -> frozenset[str]:
    """Return units reached with a strictly positive native method score."""
    return frozenset(unit_id for unit_id, score in scores.items() if score > 0.0)


def rank_score_map(
    scores: Mapping[str, float], candidates: Iterable[str]
) -> tuple[str, ...]:
    """Order a candidate subset by descending score and stable unit ID."""
    candidate_ids = frozenset(candidates)
    missing = candidate_ids - scores.keys()
    if missing:
        raise ValueError(f"Unknown candidate unit IDs: {sorted(missing)}")
    return tuple(sorted(candidate_ids, key=lambda unit_id: (-scores[unit_id], unit_id)))
