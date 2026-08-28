"""TF-IDF baseline ranker over TagGraph notes (the lexical floor's other half).

One document = one note. Smoothed TF-IDF (raw term counts, sklearn's default
smooth-idf, L2-normalized document vectors) ranked by cosine similarity to
the query vector. Tokenizer = `query_token_list`, the same one bm25.py uses,
so the only difference between this and BM25Scorer is the ranking function:
BM25's saturating term-frequency + document-length normalization vs. TF-IDF's
linear term-frequency + cosine normalization.

This is deliberately not the `tag_graph_tfidf` variant in retrieval.py: that
one is an IDF-weighted overlap ratio over a token set (no term-frequency
term at all) folded into the tag/ontology graph walk. This module is a flat
ranker over raw note content, architecturally identical to BM25Scorer, so
TF-IDF vs BM25 comparisons hold the retrieval strategy fixed and vary only
the scoring formula.
"""
from typing import Dict, List

from sklearn.feature_extraction.text import TfidfVectorizer

from .models import RetrievalHit
from .util import query_token_list


def _tokens(text: str) -> List[str]:
    return query_token_list(text)


class TfidfScorer:
    def __init__(self):
        self._paths: List[str] = []
        self._contents: Dict[str, str] = {}
        self._vectorizer = None
        self._doc_matrix = None

    def index(self, notes: Dict[str, str]) -> None:
        """notes: {note_path: note_content}. Call per case."""
        self._paths = list(notes.keys())
        self._contents = notes
        if self._paths:
            self._vectorizer = TfidfVectorizer(analyzer=_tokens, norm="l2", smooth_idf=True)
            self._doc_matrix = self._vectorizer.fit_transform([notes[p] for p in self._paths])
        else:
            self._vectorizer = None
            self._doc_matrix = None

    def rank(self, query: str) -> List[str]:
        if self._vectorizer is None:
            return []
        query_vector = self._vectorizer.transform([query])
        scores = (self._doc_matrix @ query_vector.T).toarray().ravel()
        order = sorted(range(len(self._paths)), key=lambda i: -scores[i])
        return [self._paths[i] for i in order]


def tfidf_search(scorer: "TfidfScorer", query: str, k: int,
                  depth: int = 200) -> List[RetrievalHit]:
    ranked = scorer.rank(query)[:depth]
    n = len(ranked)
    return [RetrievalHit(path=p, score=float(n - i),
                         content=scorer._contents.get(p, ""))
            for i, p in enumerate(ranked)][:k]
