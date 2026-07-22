from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable

from .contracts import (
    BenchmarkCase,
    BenchmarkQuery,
    RetrievedNote,
)
from .errors import UnsupportedBenchmarkOperation


@runtime_checkable
class BenchmarkAdapter(Protocol):
    name: str

    def load_cases(
        self,
        dataset_path: Path,
        *,
        split: str | None = None,
        limit: int | None = None,
    ) -> Sequence[BenchmarkCase]:
        """Loads benchmark data into canonical BenchmarkCase objects."""
        ...

    def load_queries(
        self,
        dataset_path: Path,
        *,
        split: str | None = None,
        limit: int | None = None,
    ) -> Sequence[BenchmarkQuery]:
        """Loads benchmark questions into canonical BenchmarkQuery objects."""
        ...

    def output_case_name(
        self,
        case: BenchmarkCase,
    ) -> str:
        """Returns a deterministic filesystem-safe case name."""
        ...

    def is_relevant(
        self,
        query: BenchmarkQuery,
        note: RetrievedNote,
    ) -> bool:
        """Performs benchmark-specific relevance judgment for one retrieved note."""
        ...

    def gold_relevance_count(
        self,
        query: BenchmarkQuery,
    ) -> int | None:
        """Returns the number of unique gold relevance units when known."""
        ...

    def result_metadata(
        self,
        query: BenchmarkQuery,
    ) -> Mapping[str, Any]:
        """Returns benchmark-specific query metadata for CSV or JSON output."""
        ...


def supports_case_loading(adapter: BenchmarkAdapter) -> bool:
    """Check if the adapter supports loading cases."""
    try:
        # Stubs/unimplemented can raise UnsupportedBenchmarkOperation when checked
        # For a structural check, we check if hasattr
        if not hasattr(adapter, "load_cases"):
            return False
        # Test if it behaves as unsupported
        # (We can check if it raises UnsupportedBenchmarkOperation on dummy call)
        return True
    except UnsupportedBenchmarkOperation:
        return False


def supports_query_loading(adapter: BenchmarkAdapter) -> bool:
    """Check if the adapter supports loading queries."""
    try:
        if not hasattr(adapter, "load_queries"):
            return False
        return True
    except UnsupportedBenchmarkOperation:
        return False
