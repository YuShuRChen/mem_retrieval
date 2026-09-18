"""Neutral benchmark adapter contract shared by ingestion and evaluation."""

from abc import ABC, abstractmethod
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

from .contracts import (
    BenchmarkCase,
    BenchmarkQuery,
    RetrievedNote,
)


class BenchmarkAdapter(ABC):
    """Abstract base class defining contracts and shared helpers for benchmark adapters."""
    name: str

    @abstractmethod
    def load_cases(
        self,
        dataset_path: Path,
        *,
        split: str | None = None,
        limit: int | None = None,
    ) -> Sequence[BenchmarkCase]:
        """Loads benchmark data into canonical BenchmarkCase objects."""
        ...

    @abstractmethod
    def load_queries(
        self,
        dataset_path: Path,
        *,
        split: str | None = None,
        limit: int | None = None,
    ) -> Sequence[BenchmarkQuery]:
        """Loads benchmark questions into canonical BenchmarkQuery objects."""
        ...

    @abstractmethod
    def output_case_name(
        self,
        case: BenchmarkCase,
    ) -> str:
        """Returns a deterministic filesystem-safe case name."""
        ...

    @abstractmethod
    def is_relevant(
        self,
        query: BenchmarkQuery,
        note: RetrievedNote,
    ) -> bool:
        """Performs benchmark-specific relevance judgment for one retrieved note."""
        ...

    @abstractmethod
    def gold_relevance_count(
        self,
        query: BenchmarkQuery,
    ) -> int | None:
        """Returns the number of unique gold relevance units when known."""
        ...

    @abstractmethod
    def result_metadata(
        self,
        query: BenchmarkQuery,
    ) -> Mapping[str, Any]:
        """Returns benchmark-specific query metadata for CSV or JSON output."""
        ...

    @staticmethod
    def _validate_limit(limit: int | None) -> None:
        """Validates that limit is non-negative when specified."""
        if limit is not None and limit < 0:
            raise ValueError("Limit must be non-negative")

    @staticmethod
    def _sanitize_case_id(case_id: str) -> str:
        """Sanitizes a case identifier for safe filesystem usage."""
        return re.sub(r"[^\w-]", "_", case_id)
