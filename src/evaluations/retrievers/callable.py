from typing import Any, Callable, Sequence

from src.evaluations.benchmarking.evaluation_protocols import RawRetrievedItem


class CallableRetriever:
    """Wrapper that adapts a custom search callable to the NoteRetriever interface."""
    def __init__(
        self,
        search_fn: Callable[[str, int], Sequence[Any]],
    ):
        self.search_fn = search_fn

    def search(
        self,
        query: str,
        *,
        depth: int,
    ) -> Sequence[RawRetrievedItem]:
        results = self.search_fn(query, depth)
        validated = []
        for item in results:
            if isinstance(item, RawRetrievedItem):
                validated.append(item)
            elif isinstance(item, dict):
                if "filename" not in item or "score" not in item:
                    raise ValueError(f"Dict item must contain 'filename' and 'score': {item}")
                validated.append(
                    RawRetrievedItem(
                        filename=item["filename"],
                        score=float(item["score"]),
                        path=item.get("path"),
                        metadata=item.get("metadata", {})
                    )
                )
            else:
                raise ValueError(f"Invalid retrieval item type: {type(item)}")
        return validated
