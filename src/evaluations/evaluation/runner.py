from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from src.benchmarks.adapter import BenchmarkAdapter
from src.benchmarks.contracts import (
    BenchmarkCase,
    BenchmarkQuery,
    EvaluationCaseResult,
    QueryEvaluationResult,
    RetrievedNote,
)
from src.evaluations.evaluation.protocols import (
    AnswerGenerator,
    AnswerScorer,
    NoteRetriever,
    NoteRetrieverFactory,
    RawRetrievedItem,
)
from src.evaluations.evaluation.note_index import NoteSourceIndex, build_note_source_index
from src.evaluations.evaluation.retrieval_metrics import calculate_retrieval_metrics


@dataclass(frozen=True)
class EvaluationConfig:
    retrieval_depth: int = 40
    result_limit: int | None = None
    metric_cutoffs: tuple[int, ...] = (1, 3, 5)
    deduplicate_by_source_id: bool = False
    answer_context_limit: int = 5
    error_policy: str = "record"          # "raise" | "record"
    missing_file_policy: str = "skip"      # "strict" | "skip" | "record"

    def __post_init__(self):
        if self.retrieval_depth <= 0:
            raise ValueError("retrieval_depth must be positive")
        if self.result_limit is not None and self.result_limit <= 0:
            raise ValueError("result_limit must be positive")
        if not self.metric_cutoffs:
            raise ValueError("metric_cutoffs cannot be empty")
        if any(c <= 0 for c in self.metric_cutoffs):
            raise ValueError("metric_cutoffs must be positive")
        if self.answer_context_limit < 0:
            raise ValueError("answer_context_limit must be non-negative")
        if self.error_policy not in ("raise", "record"):
            raise ValueError(f"Invalid error_policy: {self.error_policy}")
        if self.missing_file_policy not in ("strict", "skip", "record"):
            raise ValueError(f"Invalid missing_file_policy: {self.missing_file_policy}")


def deduplicate_ranked_notes(
    notes: Sequence[RetrievedNote],
    *,
    by_source_id: bool,
) -> tuple[RetrievedNote, ...]:
    """Deduplicates ranked notes keeping only the first occurrence for each source ID."""
    if not by_source_id:
        return tuple(notes)

    seen_sources = set()
    deduped = []

    for note in notes:
        if note.source_id is not None:
            if note.source_id not in seen_sources:
                seen_sources.add(note.source_id)
                deduped.append(note)
        else:
            key = (None, note.filename)
            if key not in seen_sources:
                seen_sources.add(key)
                deduped.append(note)

    reassigned = []
    for rank, note in enumerate(deduped, start=1):
        reassigned.append(
            RetrievedNote(
                filename=note.filename,
                path=note.path,
                rank=rank,
                score=note.score,
                text=note.text,
                source_id=note.source_id,
                metadata=note.metadata
            )
        )
    return tuple(reassigned)


def materialize_retrieved_note(
    raw: RawRetrievedItem,
    *,
    case_dir: Path,
    source_index: NoteSourceIndex,
    rank: int,
) -> RetrievedNote:
    """Resolves note file path, checks for directory traversal, reads text and source ID."""
    if Path(raw.filename).name != raw.filename:
        raise ValueError(
            f"Invalid retrieved filename '{raw.filename}': path traversal or subdirectory paths are not allowed."
        )
        
    path = (case_dir / raw.filename).resolve()

    # Path traversal validation
    try:
        path.relative_to(case_dir.resolve())
    except ValueError as e:
        raise ValueError(f"Path traversal detected: {path} is outside {case_dir}") from e

    if not path.exists():
        raise FileNotFoundError(f"Note file not found: {path}")

    text = path.read_text(encoding="utf-8")
    entry = source_index.resolve_filename(path.name)
    source_id = entry.source_id if entry else None
    metadata = dict(raw.metadata)
    if entry is not None:
        metadata.update(
            {
                "interaction_id": entry.interaction_id,
                "session_id": entry.session_id,
                "note_date": entry.note_date,
                "note_ordinal": entry.note_ordinal,
            }
        )

    return RetrievedNote(
        filename=path.name,
        path=path,
        rank=rank,
        score=raw.score,
        text=text,
        source_id=source_id,
        metadata=metadata,
    )


def aggregate_case_evaluation_metrics(
    queries: Sequence[QueryEvaluationResult],
    cutoffs: Sequence[int]
) -> dict[str, Any]:
    """Aggregate average metrics across successful retrieval and answer queries in case."""
    retrieval_queries = [
        q for q in queries
        if getattr(q, "retrieval_error", None) is None and (getattr(q, "error", None) is None or getattr(q, "answer_error", None) is not None)
    ]
    answer_queries = [
        q for q in queries
        if getattr(q, "answer_error", None) is None and getattr(q, "error", None) is None
    ]

    metrics = {}

    if retrieval_queries:
        num_ret = len(retrieval_queries)
        avg_mrr = sum(q.reciprocal_rank for q in retrieval_queries) / num_ret
        metrics["mrr"] = avg_mrr

        for cutoff in cutoffs:
            avg_hit = sum(q.hit_at.get(cutoff, 0.0) for q in retrieval_queries) / num_ret
            metrics[f"hit_at_{cutoff}"] = avg_hit

            recalls = [q.recall_at.get(cutoff) for q in retrieval_queries if q.recall_at.get(cutoff) is not None]
            if recalls:
                metrics[f"recall_at_{cutoff}"] = sum(recalls) / len(recalls)
            else:
                metrics[f"recall_at_{cutoff}"] = None

    if answer_queries:
        f1s = [q.answer_f1 for q in answer_queries if q.answer_f1 is not None]
        if f1s:
            metrics["answer_f1"] = sum(f1s) / len(f1s)

        ems = [q.answer_exact_match for q in answer_queries if q.answer_exact_match is not None]
        if ems:
            metrics["answer_exact_match"] = sum(ems) / len(ems)

        primary_scores = [
            q.answer_primary_score
            for q in answer_queries
            if q.answer_primary_score is not None
        ]
        if primary_scores:
            metrics["answer_primary_score"] = (
                sum(primary_scores) / len(primary_scores)
            )

    return metrics


class BenchmarkEvaluationRunner:
    """Benchmark-neutral coordinator executing the retrieval and QA evaluation flow."""
    def __init__(
        self,
        *,
        adapter: BenchmarkAdapter,
        retriever_factory: NoteRetrieverFactory,
        answer_generator: Optional[AnswerGenerator] = None,
        answer_scorer: Optional[AnswerScorer] = None,
        config: Optional[EvaluationConfig] = None,
        log_fn: Callable[[str], None] = print,
    ):
        self.adapter = adapter
        self.retriever_factory = retriever_factory
        self.answer_generator = answer_generator
        self.answer_scorer = answer_scorer
        self.config = config or EvaluationConfig()
        self.log_fn = log_fn

    def evaluate_query(
        self,
        *,
        case: BenchmarkCase,
        query: BenchmarkQuery,
        case_dir: Path,
        source_index: NoteSourceIndex,
        retriever: NoteRetriever,
    ) -> QueryEvaluationResult:
        """Evaluates a single query against a case directory."""
        if query.case_id != case.case_id:
            raise ValueError(f"Query case_id {query.case_id} != case case_id {case.case_id}")
        if query.benchmark != case.benchmark:
            raise ValueError(f"Query benchmark {query.benchmark} != case benchmark {case.benchmark}")
        if case.benchmark != self.adapter.name:
            raise ValueError(f"Case benchmark {case.benchmark} != adapter name {self.adapter.name}")

        try:
            return self._evaluate_query_impl(
                case=case,
                query=query,
                case_dir=case_dir,
                source_index=source_index,
                retriever=retriever
            )
        except Exception as e:
            if self.config.error_policy == "raise":
                raise e

            # Record failed query result
            hit_at = {c: 0.0 for c in self.config.metric_cutoffs}
            recall_at = {
                c: 0.0 if self.adapter.gold_relevance_count(query) is not None else None 
                for c in self.config.metric_cutoffs
            }

            err_msg = f"{type(e).__name__}: {e}"
            return QueryEvaluationResult(
                benchmark=self.adapter.name,
                case_id=case.case_id,
                query_id=query.query_id,
                question_type=query.question_type,
                question=query.question,
                gold_answer=query.gold_answer,
                predicted_answer="",
                reciprocal_rank=0.0,
                hit_at=hit_at,
                recall_at=recall_at,
                answer_f1=None,
                answer_exact_match=None,
                retrieved_notes=(),
                relevance_flags=(),
                error=err_msg,
                retrieval_error=err_msg,
                answer_error=err_msg,
                metadata=self.adapter.result_metadata(query)
            )

    def _evaluate_query_impl(
        self,
        case: BenchmarkCase,
        query: BenchmarkQuery,
        case_dir: Path,
        source_index: NoteSourceIndex,
        retriever: NoteRetriever,
    ) -> QueryEvaluationResult:
        raw_items = retriever.search(query.question, depth=self.config.retrieval_depth)

        materialized = []
        skipped_count = 0
        for idx, raw in enumerate(raw_items):
            current_rank = idx + 1 - skipped_count
            try:
                note = materialize_retrieved_note(
                    raw,
                    case_dir=case_dir,
                    source_index=source_index,
                    rank=current_rank
                )
                materialized.append(note)
            except FileNotFoundError as e:
                if self.config.missing_file_policy == "strict":
                    raise e
                elif self.config.missing_file_policy == "record":
                    raise e
                elif self.config.missing_file_policy == "skip":
                    skipped_count += 1
                    continue

        # Optional source ID de-duplication
        notes_dedup = deduplicate_ranked_notes(
            materialized,
            by_source_id=self.config.deduplicate_by_source_id
        )

        # Apply result limit
        if self.config.result_limit is not None:
            notes_limit = notes_dedup[:self.config.result_limit]
        else:
            notes_limit = notes_dedup

        # Reassign ranks to 1..N
        notes = []
        for r_idx, note in enumerate(notes_limit, start=1):
            notes.append(
                RetrievedNote(
                    filename=note.filename,
                    path=note.path,
                    rank=r_idx,
                    score=note.score,
                    text=note.text,
                    source_id=note.source_id,
                    metadata=note.metadata
                )
            )

        # Delegate relevance judging to adapter
        relevance_flags = tuple(self.adapter.is_relevant(query, note) for note in notes)
        gold_count = self.adapter.gold_relevance_count(query)

        retrieval_metrics = calculate_retrieval_metrics(
            notes=notes,
            relevance_flags=relevance_flags,
            cutoffs=self.config.metric_cutoffs,
            gold_relevance_count=gold_count
        )

        predicted_answer = ""
        answer_f1 = None
        answer_exact_match = None
        answer_primary_score = None
        error_str = None

        if self.answer_generator is not None:
            try:
                context_notes = notes[:self.config.answer_context_limit]
                predicted_answer = self.answer_generator.generate(
                    query=query,
                    retrieved_notes=context_notes
                )

                if self.answer_scorer is not None:
                    scores = self.answer_scorer.score(
                        predicted=predicted_answer,
                        gold=query.gold_answer,
                        query=query,
                    )
                    answer_f1 = scores.get("answer_f1")
                    answer_exact_match = scores.get("answer_exact_match")
                    answer_primary_score = scores.get("answer_primary_score")
            except Exception as e:
                if self.config.error_policy == "raise":
                    raise e
                error_str = f"AnswerGenerationError: {e}"

        metadata = dict(query.metadata)
        metadata.update(self.adapter.result_metadata(query))

        hit_at = {c: retrieval_metrics[f"hit_at_{c}"] for c in self.config.metric_cutoffs}
        recall_at = {c: retrieval_metrics[f"recall_at_{c}"] for c in self.config.metric_cutoffs}

        return QueryEvaluationResult(
            benchmark=self.adapter.name,
            case_id=case.case_id,
            query_id=query.query_id,
            question_type=query.question_type,
            question=query.question,
            gold_answer=query.gold_answer,
            predicted_answer=predicted_answer,
            reciprocal_rank=retrieval_metrics["mrr"],
            hit_at=hit_at,
            recall_at=recall_at,
            answer_f1=answer_f1,
            answer_exact_match=answer_exact_match,
            answer_primary_score=answer_primary_score,
            retrieved_notes=tuple(notes),
            relevance_flags=relevance_flags,
            error=error_str,
            retrieval_error=None,
            answer_error=error_str,
            metadata=metadata
        )

    def evaluate_case(
        self,
        *,
        case: BenchmarkCase,
        queries: Sequence[BenchmarkQuery],
        case_dir: Path,
        note_identity_version: Optional[str] = None,
     ) -> EvaluationCaseResult:
        """Evaluates a batch of queries against a case directory."""
        manifest_version = None
        manifest_path = case_dir / "ingestion_manifest.json"
        if manifest_path.exists():
            try:
                from src.ingestion.manifest import read_ingestion_manifest
                manifest = read_ingestion_manifest(manifest_path)
                manifest_version = manifest.source_identity.get("note_identity_version")
            except Exception as e:
                raise ValueError(
                    f"Invalid ingestion manifest for case {case.case_id}: {e}"
                ) from e

        if note_identity_version is not None and manifest_version is not None:
            if note_identity_version != manifest_version:
                raise ValueError(
                    f"Conflict: note-identity version override '{note_identity_version}' "
                    f"does not match manifest version '{manifest_version}'."
                )

        resolved_version = note_identity_version or manifest_version
        if case.benchmark == "longmemeval" and resolved_version is None:
            resolved_version = next(
                (
                    inter.metadata.get("message_normalization_version")
                    for inter in case.interactions
                    if inter.metadata.get("message_normalization_version")
                ),
                "compact_v0",
            )

        if resolved_version is not None and resolved_version not in ("compact_v0", "reserved_slots_v1", "role_aware_messages_v2"):
            raise ValueError(
                f"Unsupported note-identity version '{resolved_version}' for case {case.case_id}. "
                f"Allowed values are 'compact_v0', 'reserved_slots_v1', 'role_aware_messages_v2'."
            )

        source_index = build_note_source_index(case, note_identity_version=resolved_version)
        try:
            retriever = self.retriever_factory(case_dir=case_dir)
            retriever_err = None
        except Exception as e:
            if self.config.error_policy == "raise":
                raise e
            retriever = None
            retriever_err = e

        results = []
        for q in queries:
            if retriever_err is not None:
                hit_at = {c: 0.0 for c in self.config.metric_cutoffs}
                recall_at = {
                    c: 0.0 if self.adapter.gold_relevance_count(q) is not None else None 
                    for c in self.config.metric_cutoffs
                }
                res = QueryEvaluationResult(
                    benchmark=self.adapter.name,
                    case_id=case.case_id,
                    query_id=q.query_id,
                    question_type=q.question_type,
                    question=q.question,
                    gold_answer=q.gold_answer,
                    predicted_answer="",
                    reciprocal_rank=0.0,
                    hit_at=hit_at,
                    recall_at=recall_at,
                    answer_f1=None,
                    answer_exact_match=None,
                    retrieved_notes=(),
                    relevance_flags=(),
                    error=f"{type(retriever_err).__name__}: {retriever_err}",
                    retrieval_error=f"{type(retriever_err).__name__}: {retriever_err}",
                    answer_error=f"{type(retriever_err).__name__}: {retriever_err}",
                    metadata=self.adapter.result_metadata(q)
                )
            else:
                res = self.evaluate_query(
                    case=case,
                    query=q,
                    case_dir=case_dir,
                    source_index=source_index,
                    retriever=retriever
                )
            results.append(res)

        case_metrics = aggregate_case_evaluation_metrics(results, self.config.metric_cutoffs)

        return EvaluationCaseResult(
            benchmark=self.adapter.name,
            case_id=case.case_id,
            queries=tuple(results),
            metrics=case_metrics
        )
