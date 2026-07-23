from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any, Mapping

# 3. Define Identifier Types
BenchmarkName = str
CaseId = str
InteractionId = str
SourceId = str
QueryId = str

# 4. Define BenchmarkInteraction
@dataclass(frozen=True)
class BenchmarkInteraction:
    interaction_id: InteractionId
    source_id: SourceId
    user_text: str
    assistant_text: str
    occurred_at: datetime
    note_date: date
    session_id: str | None = None
    note_ordinal: int | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.note_ordinal is not None and self.note_ordinal < 1:
            raise ValueError("note_ordinal must be positive when provided")

# 5. Define BenchmarkCase
@dataclass(frozen=True)
class BenchmarkCase:
    benchmark: BenchmarkName
    case_id: CaseId
    display_name: str
    interactions: tuple[BenchmarkInteraction, ...] = field(default_factory=tuple)
    metadata: Mapping[str, Any] = field(default_factory=dict)

# 6. Define RelevanceAnnotations
@dataclass(frozen=True)
class RelevanceAnnotation:
    source_ids: tuple[str, ...] = field(default_factory=tuple)
    expected_substrings: tuple[str, ...] = field(default_factory=tuple)
    evidence_ids: tuple[str, ...] = field(default_factory=tuple)
    metadata: Mapping[str, Any] = field(default_factory=dict)

# 7. Define BenchmarkQuery
@dataclass(frozen=True)
class BenchmarkQuery:
    benchmark: BenchmarkName
    query_id: QueryId
    case_id: CaseId
    question: str
    gold_answer: str
    question_type: str = ""
    relevance: RelevanceAnnotation = field(default_factory=RelevanceAnnotation)
    metadata: Mapping[str, Any] = field(default_factory=dict)

# 8. Define RetrievedNote
@dataclass(frozen=True)
class RetrievedNote:
    filename: str
    path: Path
    rank: int
    score: float
    text: str
    source_id: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        # 13. Universal structural validation
        if self.rank < 1:
            raise ValueError("rank must be at least one")

# 9. Define Ingestion Results
@dataclass(frozen=True)
class InteractionIngestionResult:
    interaction_id: InteractionId
    note_path: Path | None
    skipped_existing: bool
    memory_worthy: bool
    stage_status: Mapping[str, str] = field(default_factory=dict)
    metrics: Mapping[str, Any] = field(default_factory=dict)

@dataclass(frozen=True)
class IngestionCaseResult:
    benchmark: BenchmarkName
    case_id: CaseId
    output_dir: Path
    interactions: tuple[InteractionIngestionResult, ...] = field(default_factory=tuple)
    processed_count: int = 0
    skipped_count: int = 0
    failed_count: int = 0
    metrics: Mapping[str, Any] = field(default_factory=dict)

# 10. Define Evaluation Results
@dataclass(frozen=True)
class QueryEvaluationResult:
    benchmark: BenchmarkName
    case_id: CaseId
    query_id: QueryId
    question_type: str
    question: str
    gold_answer: str
    predicted_answer: str

    reciprocal_rank: float
    hit_at: Mapping[int, float] = field(default_factory=dict)
    recall_at: Mapping[int, float | None] = field(default_factory=dict)

    answer_f1: float | None = None
    answer_exact_match: float | None = None

    retrieved_notes: tuple[RetrievedNote, ...] = field(default_factory=tuple)
    relevance_flags: tuple[bool, ...] = field(default_factory=tuple)

    error: str | None = None
    retrieval_error: str | None = None
    answer_error: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

@dataclass(frozen=True)
class EvaluationCaseResult:
    benchmark: BenchmarkName
    case_id: CaseId
    queries: tuple[QueryEvaluationResult, ...] = field(default_factory=tuple)
    metrics: Mapping[str, Any] = field(default_factory=dict)
