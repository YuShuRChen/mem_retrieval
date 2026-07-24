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
    """Lazily preserve workflow exports without creating import cycles."""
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
