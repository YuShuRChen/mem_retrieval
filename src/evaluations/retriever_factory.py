from pathlib import Path
from typing import Any, Mapping, Optional

from .benchmarking.evaluation_protocols import NoteRetriever, NoteRetrieverFactory
from .retrievers.taggraph import TagGraphRetriever
from .retrievers.adaptive_graph import AdaptiveGraphRetriever
from .retrievers.openclaw import OpenClawRetriever


def create_retriever_factory(
    *,
    method: str,
    method_options: Optional[Mapping[str, Any]] = None,
) -> NoteRetrieverFactory:
    """Creates a NoteRetrieverFactory for a given retrieval method."""
    method_normalized = method.strip().lower()
    
    # Supported methods mapping
    supported = ("tag_graph", "tag_graph_tfidf", "adaptive_graph", "openclaw")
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
            return AdaptiveGraphRetriever(case_dir=case_dir, method_options=method_options)
        elif method_normalized == "openclaw":
            raise NotImplementedError("OpenClaw retrieval method is currently stubbed and unavailable.")
        else:
            raise ValueError(f"Unimplemented method factory: {method_normalized}")

    return factory
