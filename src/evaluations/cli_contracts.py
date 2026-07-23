from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Tuple

from .benchmarking.contracts import BenchmarkCase


class CacheMode(str, Enum):
    DEFAULT = "default"
    DISABLED = "disabled"
    REFRESH = "refresh"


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
    """Slices and limits a sequence of BenchmarkCase objects."""
    if selection.start_index is not None and selection.start_index < 0:
        raise ValueError(f"start_index must be >= 0, got {selection.start_index}")
    if selection.end_index is not None and selection.end_index < 0:
        raise ValueError(f"end_index must be >= 0, got {selection.end_index}")
    if selection.limit is not None and selection.limit < 0:
        raise ValueError(f"limit must be >= 0, got {selection.limit}")

    start = selection.start_index if selection.start_index is not None else 0
    end = selection.end_index if selection.end_index is not None else len(cases)

    sliced = cases[start:end]
    if selection.limit is not None:
        sliced = sliced[:selection.limit]

    return tuple(sliced)


@dataclass(frozen=True)
class IngestionOptions:
    benchmark: str
    dataset_path: Path
    output_root: Path
    split: Optional[str]
    selection: CaseSelection
    provider: str
    model: str
    workers: int
    ingestion_mode: Optional[str]
    cache_mode: CacheMode
    provider_attempts: int
    validation_attempts: int
    case_attempts: int
    rendering_mode: Optional[str] = None


@dataclass(frozen=True)
class EvaluationOptions:
    benchmark: str
    dataset_path: Path
    preextracted_root: Path
    output_csv: Path
    output_json: Optional[Path]
    split: Optional[str]
    selection: CaseSelection
    query_limit: Optional[int]
    question_type: Optional[str]
    method: str
    retrieval_depth: Optional[int]
    result_limit: Optional[int]
    answer_context_limit: Optional[int]
    retrieval_only: bool
    ingestion_mode: Optional[str]
    rendering_mode: Optional[str] = None
    note_identity_version: Optional[str] = None
