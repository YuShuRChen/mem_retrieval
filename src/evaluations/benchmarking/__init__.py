"""Canonical shared contracts and documented compatibility exports."""

from typing import TYPE_CHECKING, Any

from src.benchmarks.adapter import BenchmarkAdapter
from src.benchmarks.contracts import (
    BenchmarkCase,
    BenchmarkInteraction,
    BenchmarkQuery,
    RelevanceAnnotation,
    RetrievedNote,
)
from src.ingestion.results import CaseRunSummary

if TYPE_CHECKING:
    from src.evaluations.evaluation.runner import BenchmarkEvaluationRunner
    from src.benchmarks.ingestion_rendering import (
        DefaultInteractionRenderer,
        InteractionRenderer,
    )

__all__ = (
    "BenchmarkAdapter",
    "BenchmarkCase",
    "BenchmarkInteraction",
    "BenchmarkQuery",
    "RelevanceAnnotation",
    "RetrievedNote",
    "BenchmarkEvaluationRunner",
    "InteractionRenderer",
    "DefaultInteractionRenderer",
    "CaseRunSummary",
)


def __getattr__(name: str) -> Any:
    """Resolve supported workflow aliases without eager circular imports."""

    if name == "BenchmarkEvaluationRunner":
        # Deprecated compatibility export.
        # Canonical: src.evaluations.evaluation.runner.BenchmarkEvaluationRunner
        from src.evaluations.evaluation.runner import BenchmarkEvaluationRunner

        return BenchmarkEvaluationRunner
    if name in {"InteractionRenderer", "DefaultInteractionRenderer"}:
        # Deprecated compatibility exports.
        # Canonical: src.benchmarks.ingestion_rendering
        from src.benchmarks.ingestion_rendering import (
            DefaultInteractionRenderer,
            InteractionRenderer,
        )

        return {
            "InteractionRenderer": InteractionRenderer,
            "DefaultInteractionRenderer": DefaultInteractionRenderer,
        }[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
