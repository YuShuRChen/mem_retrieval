"""Dependency-free Okapi BM25 over neutral retrieval documents."""

from __future__ import annotations

import math
import statistics
from collections import Counter
from types import MappingProxyType
from typing import Iterable, Mapping

from .contracts import RetrievalDocument, RetrievalHit
from .tokenization import lexical_tokens


class BM25Retriever:
    """Rank documents with Okapi BM25 using stable document-ID tie breaks."""

    def __init__(
        self,
        documents: Iterable[RetrievalDocument],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if k1 <= 0 or not math.isfinite(k1):
            raise ValueError("k1 must be finite and positive")
        if not math.isfinite(b) or not 0 <= b <= 1:
            raise ValueError("b must be finite and in [0, 1]")

        indexed = tuple(documents)
        ids = [document.document_id for document in indexed]
        if len(ids) != len(set(ids)):
            raise ValueError("document IDs must be unique")

        self._documents = MappingProxyType(
            {document.document_id: document for document in indexed}
        )
        self.k1 = k1
        self.b = b
        self._tokens = {
            document.document_id: lexical_tokens(document.text)
            for document in indexed
        }
        self._term_counts = {
            document_id: Counter(tokens)
            for document_id, tokens in self._tokens.items()
        }
        self._lengths = {
            document_id: len(tokens)
            for document_id, tokens in self._tokens.items()
        }
        self._average_length = (
            statistics.mean(self._lengths.values()) if self._lengths else 0.0
        )

        document_frequency: Counter[str] = Counter()
        for tokens in self._tokens.values():
            document_frequency.update(set(tokens))
        count = len(indexed)
        self._idf = {
            token: math.log(
                1 + (count - frequency + 0.5) / (frequency + 0.5)
            )
            for token, frequency in document_frequency.items()
        }

    @property
    def documents(self) -> Mapping[str, RetrievalDocument]:
        return self._documents

    def score_all(self, query: str) -> dict[str, float]:
        query_terms = lexical_tokens(query)
        scores: dict[str, float] = {}
        for document_id in self._documents:
            frequencies = self._term_counts[document_id]
            length = self._lengths[document_id]
            length_ratio = (
                length / self._average_length if self._average_length else 0.0
            )
            score = 0.0
            for term in query_terms:
                frequency = frequencies.get(term, 0)
                if not frequency:
                    continue
                denominator = frequency + self.k1 * (
                    1 - self.b + self.b * length_ratio
                )
                score += self._idf.get(term, 0.0) * (
                    frequency * (self.k1 + 1) / denominator
                )
            scores[document_id] = score
        return scores

    def search(self, query: str, *, depth: int) -> tuple[RetrievalHit, ...]:
        if depth <= 0:
            raise ValueError("depth must be positive")
        scores = self.score_all(query)
        ranked = sorted(scores, key=lambda document_id: (-scores[document_id], document_id))
        return tuple(
            RetrievalHit(document_id=document_id, score=scores[document_id])
            for document_id in ranked[:depth]
        )
