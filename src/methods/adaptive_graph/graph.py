from pathlib import Path
from typing import Any, Dict, List

from src.methods.tag_graph.graph import TagGraph
from .retrieval import retrieve


class AdaptiveGraph(TagGraph):
    """Memory engine using Personalized PageRank / Random Walk with Restart (RWR) over the 5W KG."""

    #: Ablation switches understood by ``retrieve``. Anything else in
    #: ``retrieval_options`` is rejected rather than silently ignored, so a
    #: misspelled sweep parameter fails loudly instead of quietly reporting the
    #: default configuration under an ablation's name.
    RETRIEVAL_OPTION_KEYS = ("iterations", "temporal_edges", "file_seed")

    def __init__(self, storage_dir: Path, filename_len=150, llm=None,
                 retrieval_options: Dict[str, Any] = None):
        super().__init__(storage_dir, filename_len=filename_len, llm=llm)
        options = dict(retrieval_options or {})
        unknown = set(options) - set(self.RETRIEVAL_OPTION_KEYS)
        if unknown:
            raise ValueError(
                f"Unknown adaptive_graph retrieval options: {sorted(unknown)}. "
                f"Supported: {list(self.RETRIEVAL_OPTION_KEYS)}"
            )
        self.retrieval_options = options
        # Dynamic search override to run RWR
        self.engine.search = self._search_override

    def _search_override(self, query: str, k: int):
        return retrieve(query, self.engine.kg, self.engine.ontology.graph, k,
                        **self.retrieval_options)
