from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from src.evaluations.evaluation.protocols import RawRetrievedItem


class TagGraphRetriever:
    def __init__(
        self,
        *,
        case_dir: Path,
        method_options: Optional[Mapping[str, Any]] = None,
    ):
        self.case_dir = case_dir
        self.method_options = method_options or {}
        from src.methods.tag_graph.graph import TagGraph
        self.tg = TagGraph(storage_dir=self.case_dir, llm=None)
        self.tg._refresh_engine()

    def search(
        self,
        query: str,
        *,
        depth: int,
    ) -> Sequence[RawRetrievedItem]:
        options = dict(self.method_options)
        use_tfidf = options.pop("use_tfidf", False)
        hits = self.tg.engine.search(query, k=depth, use_tfidf=use_tfidf, **options)
        results = []
        for hit in hits:
            results.append(
                RawRetrievedItem(
                    filename=Path(hit.path).name,
                    score=hit.score,
                    path=Path(hit.path),
                    metadata=hit.metadata,
                )
            )
        return results
