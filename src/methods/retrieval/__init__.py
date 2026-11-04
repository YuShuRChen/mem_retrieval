"""Reusable retrieval methods over neutral text documents."""

from .contracts import DocumentRetriever, RetrievalDocument, RetrievalHit
from .factory import create_document_retriever

__all__ = (
    "DocumentRetriever",
    "RetrievalDocument",
    "RetrievalHit",
    "create_document_retriever",
)
