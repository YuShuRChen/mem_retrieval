from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from src.evaluations.evaluation.protocols import RawRetrievedItem


class AdaptiveGraphRetriever:
    def __init__(
        self,
        *,
        case_dir: Path,
        method_options: Optional[Mapping[str, Any]] = None,
    ):
        self.case_dir = case_dir
        self.method_options = dict(method_options or {})
        from src.methods.adaptive_graph.graph import AdaptiveGraph
        self.tg = AdaptiveGraph(storage_dir=self.case_dir, llm=None,
                                retrieval_options=self.method_options)
        self.tg._refresh_engine()

    def search(
        self,
        query: str,
        *,
        depth: int,
    ) -> Sequence[RawRetrievedItem]:
        hits = self.tg.engine.search(query, k=depth)
        results = []
        for hit in hits:
            results.append(
                RawRetrievedItem(
                    filename=Path(hit.path).name,
                    score=hit.score,
                    path=Path(hit.path)
                )
            )
        return results
