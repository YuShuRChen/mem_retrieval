"""BM25 baseline ranker over TagGraph notes (the lexical floor).

One document = one note. Okapi BM25 via rank_bm25, tokenizer =
`query_token_list` (same word normalization as the lexical retriever's
`query_tokens`, but keeping duplicates and order instead of collapsing to a
set, since BM25 needs real per-document term frequency to do anything).
`tfidf.py`'s TfidfScorer shares this tokenizer, so the only difference
between the two baselines is the ranking function.
"""
from typing import Dict, List

from rank_bm25 import BM25Okapi

from .models import RetrievalHit
from .util import query_token_list


def _tokens(text: str) -> List[str]:
    return query_token_list(text)


class BM25Scorer:
    def __init__(self):
        self._paths: List[str] = []
        self._contents: Dict[str, str] = {}
        self._bm25 = None

    def index(self, notes: Dict[str, str]) -> None:
        """notes: {note_path: note_content}. Call per case."""
        self._paths = list(notes.keys())
        self._contents = notes
        if self._paths:
            self._bm25 = BM25Okapi([_tokens(notes[p]) for p in self._paths])
        else:
            self._bm25 = None

    def rank(self, query: str) -> List[str]:
        if not self._bm25:
            return []
        scores = self._bm25.get_scores(_tokens(query))
        order = sorted(range(len(self._paths)), key=lambda i: -scores[i])
        return [self._paths[i] for i in order]


def bm25_search(scorer: "BM25Scorer", query: str, k: int,
                depth: int = 200) -> List[RetrievalHit]:
    ranked = scorer.rank(query)[:depth]
    n = len(ranked)
    return [RetrievalHit(path=p, score=float(n - i),
                         content=scorer._contents.get(p, ""))
            for i, p in enumerate(ranked)][:k]
