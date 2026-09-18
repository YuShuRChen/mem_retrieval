"""Compatibility adapter for adaptive retrieval through TagGraph."""

from pathlib import Path
from typing import Any, Mapping, Optional

from .taggraph import TagGraphRetriever


class AdaptiveGraphRetriever(TagGraphRetriever):
    """Backward-compatible TagGraph adapter with adaptive retrieval selected."""

    def __init__(
        self,
        *,
        case_dir: Path,
        method_options: Optional[Mapping[str, Any]] = None,
    ):
<<<<<<< HEAD
        self.case_dir = case_dir
        self.method_options = dict(method_options or {})
        from src.methods.adaptive_graph.graph import AdaptiveGraph
        self.tg = AdaptiveGraph(storage_dir=self.case_dir, llm=None,
                                retrieval_options=self.method_options)
        self.tg._refresh_engine()
=======
        options = dict(method_options or {})
        options["strategy"] = "adaptive"
        super().__init__(case_dir=case_dir, method_options=options)
>>>>>>> c5db8e008e816bd61d79f86ce28f6f4ac05c21d7


__all__ = ("AdaptiveGraphRetriever",)
