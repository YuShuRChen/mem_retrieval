"""Protocols shared by evaluation runners and retriever adapters."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence


@dataclass(frozen=True)
class RawRetrievedItem:
    filename: str
    score: float
    path: Path | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


class NoteRetriever(Protocol):
    def search(
        self,
        query: str,
        *,
        depth: int,
    ) -> Sequence[RawRetrievedItem]:
        """Search structured memory for relevant note files."""
        ...


class NoteRetrieverFactory(Protocol):
    def __call__(
        self,
        *,
        case_dir: Path,
    ) -> NoteRetriever:
        """Create a NoteRetriever instance bound to a case directory."""
        ...


from src.benchmarks.contracts import BenchmarkQuery, RetrievedNote


class AnswerGenerator(Protocol):
    def generate(
        self,
        *,
        query: BenchmarkQuery,
        retrieved_notes: Sequence[RetrievedNote],
    ) -> str:
        """Generate final predicted answer string from context notes."""
        ...


class AnswerScorer(Protocol):
    def score(
        self,
        *,
        predicted: str,
        gold: str,
        query: BenchmarkQuery | None = None,
    ) -> Mapping[str, float | None]:
        """Compute benchmark-native and diagnostic answer metrics."""
        ...
