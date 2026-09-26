"""Benchmark-neutral loading helpers for interactive retrieval traces."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.benchmarks.adapter import BenchmarkAdapter
from src.benchmarks.bootstrap import get_builtin_adapter
from src.benchmarks.contracts import BenchmarkCase, BenchmarkQuery, RetrievedNote
from src.methods.tag_graph.graph import TagGraph
from src.methods.tag_graph.models import Note
from src.methods.tag_graph.notes import parse_note
from src.methods.tag_graph.retrieval.strategies.adaptive import AdaptiveRetrievalTrace

from .note_index import NoteSourceIndex, build_note_source_index


def _resolve_note_identity_version(
    case_dir: Path,
    override: str | None,
    adapter_version: str | None = None,
) -> str:
    manifest_version: str | None = None
    manifest_path = case_dir / "ingestion_manifest.json"
    if manifest_path.exists():
        from src.ingestion.manifest import read_ingestion_manifest

        manifest = read_ingestion_manifest(manifest_path)
        version = manifest.source_identity.get("note_identity_version")
        if isinstance(version, str) and version:
            manifest_version = version

    if override is not None:
        if manifest_version is not None and override != manifest_version:
            raise ValueError(
                "note_identity_version override conflicts with the corpus "
                f"manifest: {override!r} != {manifest_version!r}"
            )
        return override
    if manifest_version is not None:
        return manifest_version

    # Without a manifest, use the adapter's current identity when it records
    # one; otherwise preserve the legacy compact fallback.
    return adapter_version or "compact_v0"


@dataclass(frozen=True)
class RetrievalTraceSession:
    """One query, its corpus case, and benchmark-aware provenance helpers."""

    adapter: BenchmarkAdapter
    case: BenchmarkCase
    query: BenchmarkQuery
    case_dir: Path
    note_identity_version: str
    source_index: NoteSourceIndex
    graph: TagGraph
    trace: AdaptiveRetrievalTrace
    notes_by_filename: dict[str, Note]

    def source_id_for_path(self, path: str | Path) -> str | None:
        entry = self.source_index.resolve_filename(Path(path).name)
        return entry.source_id if entry is not None else None

    def note_for_path(self, path: str | Path) -> Note | None:
        return self.notes_by_filename.get(Path(path).name)

    def retrieved_note_for_path(
        self,
        path: str | Path,
        *,
        score: float = 0.0,
        rank: int = 1,
    ) -> RetrievedNote:
        note_path = Path(path)
        note = self.note_for_path(note_path)
        return RetrievedNote(
            filename=note_path.name,
            path=note_path,
            rank=rank,
            score=score,
            text=note.content if note is not None else "",
            source_id=self.source_id_for_path(note_path),
        )

    def is_relevant_path(self, path: str | Path, *, score: float = 0.0) -> bool:
        return self.adapter.is_relevant(
            self.query,
            self.retrieved_note_for_path(path, score=score),
        )

    def gold_labels(self) -> tuple[str, ...]:
        relevance = self.query.relevance
        return (
            tuple(relevance.evidence_ids)
            or tuple(relevance.source_ids)
            or tuple(relevance.expected_substrings)
        )


def load_retrieval_trace_session(
    *,
    benchmark: str,
    dataset_path: Path,
    corpus_root: Path,
    query_id: str,
    top_k: int = 5,
    note_identity_version: str | None = None,
    adapter: BenchmarkAdapter | None = None,
) -> RetrievalTraceSession:
    """Load a built-in benchmark query and run its adaptive retrieval trace.

    ``adapter`` is injectable for an externally registered benchmark or focused
    tests. Otherwise ``benchmark`` resolves through the built-in registry.
    """
    resolved_adapter = adapter or get_builtin_adapter(benchmark)
    queries = {
        query.query_id: query
        for query in resolved_adapter.load_queries(dataset_path)
    }
    if query_id not in queries:
        raise KeyError(
            f"Query {query_id!r} was not found in {dataset_path} for "
            f"benchmark {resolved_adapter.name!r}"
        )
    query = queries[query_id]

    cases = {
        case.case_id: case
        for case in resolved_adapter.load_cases(dataset_path)
    }
    try:
        case = cases[query.case_id]
    except KeyError as error:
        raise KeyError(
            f"Query {query_id!r} refers to missing case {query.case_id!r}"
        ) from error

    case_dir = corpus_root / resolved_adapter.output_case_name(case)
    if not case_dir.exists():
        raise FileNotFoundError(
            f"Corpus case directory does not exist: {case_dir}. "
            "Check BENCHMARK, CORPUS_ROOT, and the corpus model directory."
        )

    resolved_identity = _resolve_note_identity_version(
        case_dir,
        note_identity_version,
        next(
            (
                inter.metadata.get("message_normalization_version")
                for inter in case.interactions
                if inter.metadata.get("message_normalization_version")
            ),
            None,
        ),
    )
    source_index = build_note_source_index(
        case,
        note_identity_version=resolved_identity,
    )

    graph = TagGraph(
        storage_dir=case_dir,
        llm=None,
        retrieval_strategy="adaptive",
    )
    graph._refresh_engine()
    trace = graph.engine.trace_search(query.question, k=top_k)

    notes_by_filename = {}
    for note_path in case_dir.glob("*.md"):
        if source_index.resolve_filename(note_path.name) is None:
            continue
        notes_by_filename[note_path.name] = parse_note(
            {"path": str(note_path), "content": note_path.read_text(encoding="utf-8")}
        )

    return RetrievalTraceSession(
        adapter=resolved_adapter,
        case=case,
        query=query,
        case_dir=case_dir,
        note_identity_version=resolved_identity,
        source_index=source_index,
        graph=graph,
        trace=trace,
        notes_by_filename=notes_by_filename,
    )
