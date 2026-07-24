"""Canonical shared contracts and documented compatibility exports."""

from typing import TYPE_CHECKING, Any

from .adapter import BenchmarkAdapter
from .contracts import (
    BenchmarkCase,
    BenchmarkInteraction,
    BenchmarkQuery,
    RelevanceAnnotation,
    RetrievedNote,
)
from .runtime_contracts import CaseRunSummary

if TYPE_CHECKING:
    from src.evaluations.evaluation.runner import BenchmarkEvaluationRunner
    from src.evaluations.ingestion.rendering import (
        DefaultInteractionRenderer,
        InteractionRenderer,
    )
    from src.evaluations.ingestion.runner import BenchmarkIngestionRunner

__all__ = (
    "BenchmarkAdapter",
    "BenchmarkCase",
    "BenchmarkInteraction",
    "BenchmarkQuery",
    "RelevanceAnnotation",
    "RetrievedNote",
    "BenchmarkIngestionRunner",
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
    if name == "BenchmarkIngestionRunner":
        # Deprecated compatibility export.
        # Canonical: src.evaluations.ingestion.runner.BenchmarkIngestionRunner
        from src.evaluations.ingestion.runner import BenchmarkIngestionRunner

        return BenchmarkIngestionRunner
    if name in {"InteractionRenderer", "DefaultInteractionRenderer"}:
        # Deprecated compatibility exports.
        # Canonical: src.evaluations.ingestion.rendering
        from src.evaluations.ingestion.rendering import (
            DefaultInteractionRenderer,
            InteractionRenderer,
        )

        return {
            "InteractionRenderer": InteractionRenderer,
            "DefaultInteractionRenderer": DefaultInteractionRenderer,
        }[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
