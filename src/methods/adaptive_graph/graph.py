from pathlib import Path
from typing import Any, Dict, List

from src.methods.tag_graph.graph import TagGraph
from .retrieval import retrieve


class AdaptiveGraph(TagGraph):
    """Memory engine using Personalized PageRank / Random Walk with Restart (RWR) over the 5W KG."""

    def __init__(self, storage_dir: Path, filename_len=150, llm=None):
        super().__init__(storage_dir, filename_len=filename_len, llm=llm)
        # Dynamic search override to run RWR
        self.engine.search = self._search_override

    def _search_override(self, query: str, k: int):
        return retrieve(query, self.engine.kg, self.engine.ontology.graph, k)
