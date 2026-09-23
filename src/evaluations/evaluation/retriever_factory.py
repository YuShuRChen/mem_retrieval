from pathlib import Path
from typing import Any, Mapping, Optional

from src.evaluations.evaluation.protocols import NoteRetriever, NoteRetrieverFactory
from src.evaluations.evaluation.retrievers.taggraph import TagGraphRetriever
from src.evaluations.evaluation.retrievers.amem import AmemRetriever


def create_retriever_factory(
    *,
    method: str,
    method_options: Optional[Mapping[str, Any]] = None,
) -> NoteRetrieverFactory:
    """Creates a NoteRetrieverFactory for a given retrieval method."""
    method_normalized = method.strip().lower()

    # ``adaptive_graph`` remains a command-line compatibility alias for the
    # adaptive strategy owned by TagGraph, not a separate storage method.
    supported = ("tag_graph", "tag_graph_tfidf", "adaptive_graph", "amem")
    if method_normalized not in supported:
        raise ValueError(f"Unknown retrieval method: {method}. Supported: {supported}")

    def factory(*, case_dir: Path) -> NoteRetriever:
        if method_normalized in ("tag_graph", "tag_graph_tfidf"):
            # tag_graph_tfidf is alias or uses special options
            options = dict(method_options or {})
            if method_normalized == "tag_graph_tfidf":
                options["use_tfidf"] = True
            elif method_normalized == "tag_graph":
                options["use_tfidf"] = False
            return TagGraphRetriever(case_dir=case_dir, method_options=options)
        elif method_normalized == "adaptive_graph":
            options = dict(method_options or {})
            # The unified CLI supplies localized-mode fields for every method;
            # they have no meaning for the adaptive strategy.
            options.pop("mode", None)
            options.pop("debug_diagnostics", None)
            if options:
                unsupported = ", ".join(sorted(options))
                raise ValueError(
                    "Unsupported adaptive retrieval options: "
                    f"{unsupported}"
                )
            return TagGraphRetriever(
                case_dir=case_dir,
                method_options={"strategy": "adaptive"},
            )
        elif method_normalized == "amem":
            options = dict(method_options or {})
            options.pop("mode", None)
            options.pop("debug_diagnostics", None)
            return AmemRetriever(case_dir=case_dir, method_options=options)
        else:
            raise ValueError(f"Unimplemented method factory: {method_normalized}")

    return factory
