"""Shared benchmark contracts and intentional compatibility exports."""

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
    """Resolve legacy package exports without eagerly importing workflow code.

    The runner and renderer names predate the dedicated ``ingestion`` and
    ``evaluation`` packages. They remain available here for compatibility;
    their canonical modules are the workflow packages referenced below.
    """
    if name == "BenchmarkEvaluationRunner":
        from src.evaluations.evaluation.runner import BenchmarkEvaluationRunner

        return BenchmarkEvaluationRunner
    if name == "BenchmarkIngestionRunner":
        from src.evaluations.ingestion.runner import BenchmarkIngestionRunner

        return BenchmarkIngestionRunner
    if name in {"InteractionRenderer", "DefaultInteractionRenderer"}:
        from src.evaluations.ingestion.rendering import (
            DefaultInteractionRenderer,
            InteractionRenderer,
        )

        return {
            "InteractionRenderer": InteractionRenderer,
            "DefaultInteractionRenderer": DefaultInteractionRenderer,
        }[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
