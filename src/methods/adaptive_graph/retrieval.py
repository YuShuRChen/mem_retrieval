"""Compatibility imports for the TagGraph adaptive retrieval strategy."""

from src.methods.tag_graph.retrieval.strategies.adaptive import (
    THRESHOLD,
    AdaptiveRetrievalStrategy,
    _get_basic_tokens,
    _get_tag_leaf_tokens,
    retrieve,
)

__all__ = ("AdaptiveRetrievalStrategy", "THRESHOLD", "retrieve")
