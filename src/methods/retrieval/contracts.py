"""Method-neutral contracts for retrieval over text documents."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Mapping, Protocol, Sequence


@dataclass(frozen=True)
class RetrievalDocument:
    """One searchable document with provenance back to benchmark history."""

    document_id: str
    text: str
    source_ids: tuple[str, ...] = ()
    interaction_ids: tuple[str, ...] = ()
    session_id: str | None = None
    occurred_at: datetime | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.document_id.strip():
            raise ValueError("document_id cannot be empty")
        if len(self.source_ids) != len(set(self.source_ids)):
            raise ValueError("source_ids must be unique")
        if len(self.interaction_ids) != len(set(self.interaction_ids)):
            raise ValueError("interaction_ids must be unique")


@dataclass(frozen=True)
class RetrievalHit:
    """A scored reference to a document already held by a retriever."""

    document_id: str
    score: float
    metadata: Mapping[str, Any] = field(default_factory=dict)


class DocumentRetriever(Protocol):
    """Common interface implemented by raw-document retrieval methods."""

    @property
    def documents(self) -> Mapping[str, RetrievalDocument]:
        ...

    def search(self, query: str, *, depth: int) -> Sequence[RetrievalHit]:
        ...
