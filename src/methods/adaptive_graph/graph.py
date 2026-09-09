"""Compatibility wrapper for adaptive TagGraph retrieval."""

from pathlib import Path

from src.methods.tag_graph.graph import TagGraph


class AdaptiveGraph(TagGraph):
    """TagGraph configured to use its adaptive retrieval strategy."""

    def __init__(self, storage_dir: Path, filename_len=150, llm=None):
        super().__init__(
            storage_dir,
            filename_len=filename_len,
            llm=llm,
            retrieval_strategy="adaptive",
        )
