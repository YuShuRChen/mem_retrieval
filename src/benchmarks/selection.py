"""Benchmark case selection shared by ingestion and evaluation commands."""

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

from src.benchmarks.contracts import BenchmarkCase


@dataclass(frozen=True)
class CaseSelection:
    split: Optional[str] = None
    start_index: Optional[int] = None
    end_index: Optional[int] = None
    limit: Optional[int] = None


def select_cases(
    cases: Sequence[BenchmarkCase],
    selection: CaseSelection,
) -> Tuple[BenchmarkCase, ...]:
    if selection.start_index is not None and selection.start_index < 0:
        raise ValueError(
            f"start_index must be >= 0, got {selection.start_index}"
        )
    if selection.end_index is not None and selection.end_index < 0:
        raise ValueError(
            f"end_index must be >= 0, got {selection.end_index}"
        )
    if selection.limit is not None and selection.limit < 0:
        raise ValueError(f"limit must be >= 0, got {selection.limit}")

    start = selection.start_index if selection.start_index is not None else 0
    end = selection.end_index if selection.end_index is not None else len(cases)
    selected = cases[start:end]
    if selection.limit is not None:
        selected = selected[: selection.limit]
    return tuple(selected)
