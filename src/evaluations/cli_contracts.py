from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Tuple

from .benchmarking.contracts import BenchmarkCase
from .ingestion.deferred_runtime import (
    DEFAULT_DEFERRED_BACKOFF_MULTIPLIER,
    DEFAULT_DEFERRED_INITIAL_WAIT_SECONDS,
    DEFAULT_DEFERRED_MAX_ATTEMPTS,
    DEFAULT_DEFERRED_MAX_WAIT_SECONDS,
    DeferredRetryConfig,
)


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
    """User intent for ingestion, with workers measured per auth slot."""

    benchmark: str
    dataset_path: Path
    output_root: Path
    split: Optional[str]
    selection: CaseSelection
    provider: str
    model: str
    ingestion_mode: Optional[str]
    cache_mode: CacheMode
    provider_attempts: int
    validation_attempts: int
    case_attempts: int
    rendering_mode: Optional[str] = None
    api_keys: tuple[str, ...] = field(default=(), repr=False)
    workers: int = 1
    retry_failed_cases_until_complete: bool = False
    deferred_initial_wait_seconds: float = (
        DEFAULT_DEFERRED_INITIAL_WAIT_SECONDS
    )
    deferred_backoff_multiplier: float = (
        DEFAULT_DEFERRED_BACKOFF_MULTIPLIER
    )
    deferred_max_wait_seconds: float = (
        DEFAULT_DEFERRED_MAX_WAIT_SECONDS
    )
    deferred_max_attempts: int = DEFAULT_DEFERRED_MAX_ATTEMPTS
    model_context_limit: Optional[int] = None
    model_output_limit: Optional[int] = None

    def __post_init__(self) -> None:
        for field_name, value in [
            ("model_context_limit", self.model_context_limit),
            ("model_output_limit", self.model_output_limit),
        ]:
            if value is not None:
                if type(value) is not int:
                    raise TypeError(
                        f"{field_name} must be an exact positive integer, got {type(value).__name__}: {value!r}"
                    )
                if value <= 0:
                    raise ValueError(
                        f"{field_name} must be a positive integer, got {value}"
                    )

        if self.workers < 1:
            raise ValueError("workers must be at least 1.")
        if not isinstance(self.retry_failed_cases_until_complete, bool):
            raise TypeError(
                "retry_failed_cases_until_complete must be a boolean."
            )
        DeferredRetryConfig(
            initial_wait_seconds=self.deferred_initial_wait_seconds,
            backoff_multiplier=self.deferred_backoff_multiplier,
            max_wait_seconds=self.deferred_max_wait_seconds,
            max_attempts=self.deferred_max_attempts,
        )
        uses_custom_deferred_timing = (
            self.deferred_initial_wait_seconds
            != DEFAULT_DEFERRED_INITIAL_WAIT_SECONDS
            or self.deferred_backoff_multiplier
            != DEFAULT_DEFERRED_BACKOFF_MULTIPLIER
            or self.deferred_max_wait_seconds
            != DEFAULT_DEFERRED_MAX_WAIT_SECONDS
            or self.deferred_max_attempts
            != DEFAULT_DEFERRED_MAX_ATTEMPTS
        )
        if (
            uses_custom_deferred_timing
            and not self.retry_failed_cases_until_complete
        ):
            raise ValueError(
                "Deferred retry timing options require "
                "retry_failed_cases_until_complete=True."
            )
        if isinstance(self.api_keys, str):
            raise TypeError(
                "api_keys must be a sequence of complete key strings."
            )
        if any(
            not isinstance(key, str) or not key.strip()
            for key in self.api_keys
        ):
            raise ValueError("API keys must be non-empty strings.")
        object.__setattr__(
            self,
            "api_keys",
            tuple(key.strip() for key in self.api_keys),
        )

    @property
    def explicit_api_key_count(self) -> int:
        return len(self.api_keys)

    @property
    def authentication_slot_count(self) -> int:
        return len(self.api_keys) if self.api_keys else 1

    @property
    def workers_per_key(self) -> int:
        return self.workers

    @property
    def total_workers(self) -> int:
        return self.workers_per_key * self.authentication_slot_count

    @property
    def api_key(self) -> Optional[str]:
        """Return the sole explicit key for legacy single-key ingestion."""

        return self.api_keys[0] if self.api_keys else None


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
    retrieval_mode: str = "baseline"
    debug_diagnostics: bool = False
