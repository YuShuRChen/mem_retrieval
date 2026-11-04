"""Expose native TagGraph retrieval through the neutral document contract."""

from __future__ import annotations

from datetime import date
from types import MappingProxyType
from pathlib import Path
from threading import RLock
from typing import Any, Mapping

from src.benchmarks.contracts import BenchmarkCase
from src.evaluations.evaluation.note_index import build_note_source_index
from src.methods.retrieval.contracts import RetrievalDocument, RetrievalHit

from .taggraph import TagGraphRetriever


_DATE_OVERRIDE_LOCK = RLock()


def _note_paths(case_dir: Path) -> tuple[Path, ...]:
    return tuple(
        sorted(
            path
            for path in case_dir.glob("*.md")
            if path.name.lower() not in {
                "ontology.md",
                "manifest.md",
                "ingestion_manifest.md",
            }
            and not path.name.lower().startswith("readme")
            and not path.name.startswith(".")
        )
    )


class TagGraphDocumentRetriever:
    """Map TagGraph file hits to documents with benchmark provenance."""

    def __init__(
        self,
        *,
        case: BenchmarkCase,
        case_dir: Path,
        method_options: Mapping[str, Any] | None = None,
        note_identity_version: str | None = None,
        reference_date: date | None = None,
    ) -> None:
        self.case_dir = case_dir
        self.reference_date = reference_date
        source_index = build_note_source_index(
            case, note_identity_version=note_identity_version
        )
        documents = {}
        for path in _note_paths(case_dir):
            entry = source_index.resolve_filename(path.name)
            documents[path.name] = RetrievalDocument(
                document_id=path.name,
                text=path.read_text(encoding="utf-8"),
                source_ids=(entry.source_id,) if entry else (),
                interaction_ids=(entry.interaction_id,) if entry else (),
                session_id=entry.session_id if entry else None,
                metadata={
                    "document_view": "native",
                    "memory_system": "tag_graph",
                    "path": str(path),
                },
            )
        self._documents = MappingProxyType(documents)
        self._retriever = TagGraphRetriever(
            case_dir=case_dir,
            method_options=method_options,
        )

    @property
    def documents(self) -> Mapping[str, RetrievalDocument]:
        return self._documents

    def search(self, query: str, *, depth: int) -> tuple[RetrievalHit, ...]:
        if self.reference_date is None:
            raw_hits = self._retriever.search(query, depth=depth)
        else:
            # Localized TagGraph retrieval reads its clock through the package
            # namespace. Evaluation fixes that clock to the end of the case
            # history so recency scores do not change with wall-clock time.
            import src.methods.tag_graph.retrieval as retrieval_package

            with _DATE_OVERRIDE_LOCK:
                original_date = retrieval_package.date
                reference_date = self.reference_date

                class EvaluationDate(date):
                    @classmethod
                    def today(cls) -> date:
                        return reference_date

                retrieval_package.date = EvaluationDate
                try:
                    raw_hits = self._retriever.search(query, depth=depth)
                finally:
                    retrieval_package.date = original_date
        hits = []
        for raw in raw_hits:
            if raw.filename not in self._documents:
                continue
            hits.append(
                RetrievalHit(
                    document_id=raw.filename,
                    score=raw.score,
                    metadata=raw.metadata,
                )
            )
        return tuple(hits)
