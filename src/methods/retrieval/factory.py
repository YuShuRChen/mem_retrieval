"""Factory for reusable document retrieval methods."""

from __future__ import annotations

from typing import Any, Iterable, Mapping

from .bm25 import BM25Retriever
from .contracts import DocumentRetriever, RetrievalDocument
from .tfidf import TfidfRetriever


DOCUMENT_RETRIEVAL_METHODS = ("bm25", "tfidf")


def create_document_retriever(
    *,
    method: str,
    documents: Iterable[RetrievalDocument],
    method_options: Mapping[str, Any] | None = None,
) -> DocumentRetriever:
    """Create an indexed retriever without coupling it to an evaluation runner."""

    normalized = method.strip().lower().replace("-", "_")
    options = dict(method_options or {})
    if normalized == "bm25":
        unsupported = set(options) - {"k1", "b"}
        if unsupported:
            raise ValueError(f"Unsupported BM25 options: {sorted(unsupported)}")
        return BM25Retriever(documents, **options)
    if normalized in {"tfidf", "tf_idf"}:
        if options:
            raise ValueError(f"Unsupported TF-IDF options: {sorted(options)}")
        return TfidfRetriever(documents)
    raise ValueError(
        f"Unknown document retrieval method: {method}. "
        f"Supported: {DOCUMENT_RETRIEVAL_METHODS}"
    )
