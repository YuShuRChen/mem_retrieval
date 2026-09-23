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
        options = dict(method_options or {})
        options["strategy"] = "adaptive"
        super().__init__(case_dir=case_dir, method_options=options)


__all__ = ("AdaptiveGraphRetriever",)
