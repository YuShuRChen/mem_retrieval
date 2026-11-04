"""Dependency-free smoothed TF-IDF cosine retrieval."""

from __future__ import annotations

import math
from collections import Counter
from types import MappingProxyType
from typing import Iterable, Mapping

from .contracts import RetrievalDocument, RetrievalHit
from .tokenization import lexical_tokens


class TfidfRetriever:
    """Rank L2-normalized raw term-frequency vectors by cosine similarity."""

    def __init__(self, documents: Iterable[RetrievalDocument]) -> None:
        indexed = tuple(documents)
        ids = [document.document_id for document in indexed]
        if len(ids) != len(set(ids)):
            raise ValueError("document IDs must be unique")

        self._documents = MappingProxyType(
            {document.document_id: document for document in indexed}
        )
        term_counts = {
            document.document_id: Counter(lexical_tokens(document.text))
            for document in indexed
        }
        document_frequency: Counter[str] = Counter()
        for counts in term_counts.values():
            # IDF counts documents containing a term, not the term's total
            # frequency across the corpus.
            document_frequency.update(counts.keys())
        count = len(indexed)
        self._idf = {
            term: math.log((1 + count) / (1 + frequency)) + 1.0
            for term, frequency in document_frequency.items()
        }
        self._vectors = {
            document_id: self._normalize(
                {
                    term: frequency * self._idf[term]
                    for term, frequency in counts.items()
                }
            )
            for document_id, counts in term_counts.items()
        }

    @staticmethod
    def _normalize(vector: Mapping[str, float]) -> dict[str, float]:
        norm = math.sqrt(sum(value * value for value in vector.values()))
        if norm == 0:
            return {}
        return {term: value / norm for term, value in vector.items()}

    @property
    def documents(self) -> Mapping[str, RetrievalDocument]:
        return self._documents

    def score_all(self, query: str) -> dict[str, float]:
        counts = Counter(lexical_tokens(query))
        query_vector = self._normalize(
            {
                term: frequency * self._idf[term]
                for term, frequency in counts.items()
                if term in self._idf
            }
        )
        return {
            document_id: sum(
                weight * query_vector.get(term, 0.0)
                for term, weight in vector.items()
            )
            for document_id, vector in self._vectors.items()
        }

    def search(self, query: str, *, depth: int) -> tuple[RetrievalHit, ...]:
        if depth <= 0:
            raise ValueError("depth must be positive")
        scores = self.score_all(query)
        ranked = sorted(scores, key=lambda document_id: (-scores[document_id], document_id))
        return tuple(
            RetrievalHit(document_id=document_id, score=scores[document_id])
            for document_id in ranked[:depth]
        )
