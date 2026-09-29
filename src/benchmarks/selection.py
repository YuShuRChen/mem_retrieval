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
    case_ids: Tuple[str, ...] = ()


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

    selected_cases: Sequence[BenchmarkCase] = cases
    if selection.case_ids:
        requested = tuple(selection.case_ids)
        if any(
            not isinstance(case_id, str) or not case_id.strip()
            for case_id in requested
        ):
            raise ValueError("case_ids must contain non-empty strings")
        if len(requested) != len(set(requested)):
            raise ValueError("case_ids must be unique")
        by_id = {case.case_id: case for case in cases}
        missing = [case_id for case_id in requested if case_id not in by_id]
        if missing:
            raise ValueError(f"Requested case IDs were not found: {missing}")
        selected_cases = tuple(by_id[case_id] for case_id in requested)

    start = selection.start_index if selection.start_index is not None else 0
    end = selection.end_index if selection.end_index is not None else len(selected_cases)
    selected = selected_cases[start:end]
    if selection.limit is not None:
        selected = selected[: selection.limit]
    return tuple(selected)
