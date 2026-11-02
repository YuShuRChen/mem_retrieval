"""Method-independent ingestion inputs, results, and extension protocols."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence

from src.ingestion.work_plan import IngestionWorkPlan


class CacheMode(str, Enum):
    DEFAULT = "default"
    DISABLED = "disabled"
    REFRESH = "refresh"


class FailureDisposition(str, Enum):
    DEFER_CASE = "defer_case"
    TERMINAL_CASE = "terminal_case"
    FATAL_RUN = "fatal_run"


@dataclass(frozen=True)
class IngestionMessage:
    role: str
    content: str
    metadata: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class IngestionTurnInput:
    turn_id: str
    source_id: str
    session_id: str | None = None
    messages: tuple[IngestionMessage, ...] = ()
    occurred_on: date | None = None
    occurred_at: datetime | None = None
    ordinal: int | None = None
    metadata: Mapping[str, object] = field(default_factory=dict)

@dataclass(frozen=True)
class IngestionCaseInput:
    source: str
    case_id: str
    artifact_name: str
    turns: tuple[IngestionTurnInput, ...]
    display_name: str = ""
    metadata: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class InteractionIngestionResult:
    interaction_id: str
    note_path: Path | None
    skipped_existing: bool
    memory_worthy: bool
    stage_status: Mapping[str, str] = field(default_factory=dict)
    metrics: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class IngestionCaseResult:
    source: str
    case_id: str
    output_dir: Path
    interactions: tuple[InteractionIngestionResult, ...] = ()
    processed_count: int = 0
    skipped_count: int = 0
    failed_count: int = 0
    metrics: Mapping[str, Any] = field(default_factory=dict)
    display_metrics: Mapping[str, object] = field(default_factory=dict)


class IngestionProgressSink(Protocol):
    def case_started(self, case: IngestionCaseInput) -> None: ...
    def turn_started(
        self,
        case: IngestionCaseInput,
        turn: IngestionTurnInput,
        index: int,
        total: int,
    ) -> None: ...
    def stage_status(self, turn_id: str, stage: str, status: str) -> None: ...
    def stage_attempt(
        self,
        turn_id: str,
        stage: str,
        attempt_kind: str,
        current: int,
        maximum: int,
    ) -> None: ...
    def turn_completed(self, result: InteractionIngestionResult) -> None: ...
    def case_completed(self, result: IngestionCaseResult) -> None: ...


class CancellationState(Protocol):
    @property
    def fatal_event(self) -> Any: ...
    @property
    def root_fatal_error(self) -> BaseException | None: ...
    def set_fatal(self, error: BaseException) -> BaseException: ...


@dataclass(frozen=True)
class IngestionRunConfig:
    source: str
    cases: tuple[IngestionCaseInput, ...]
    output_root: Path
    workers_per_slot: int
    total_workers: int
    authentication_slot_count: int
    case_attempts: int
    retry_failed_cases_until_complete: bool
    deferred_retry_config: Any
    create_worker_client: Callable[[int], Any]
    output: Any
    mark_case_dirty: Callable[[IngestionCaseInput, bool], None] | None = None
    fallback_exhausted_extraction_to_empty: bool = False


@dataclass(frozen=True)
class CaseIngestionContext:
    client: Any
    case_dir: Path
    log_fn: Callable[[str], None]
    progress: IngestionProgressSink | None = None
    output: Any = None


@dataclass(frozen=True)
class IngestionPreflightResult:
    work_plan: IngestionWorkPlan
    method_identity: Mapping[str, object] = field(default_factory=dict)


class IngestionMethodRun(Protocol):
    cancellation_state: CancellationState

    def preflight(
        self,
        cases: Sequence[IngestionCaseInput],
    ) -> IngestionPreflightResult: ...

    def ingest_case(
        self,
        case: IngestionCaseInput,
        context: CaseIngestionContext,
    ) -> IngestionCaseResult: ...

    def finalize_case_artifacts(
        self,
        case: IngestionCaseInput,
        result: IngestionCaseResult,
    ) -> None: ...

    def classify_failure(self, error: BaseException) -> FailureDisposition: ...
    def is_fatal_failure(self, error: BaseException) -> bool: ...
    def accumulate_case_result(self, result: IngestionCaseResult) -> None: ...
    def final_metrics(self) -> Mapping[str, Any]: ...


class IngestionMethod(Protocol):
    name: str

    def start_run(self, config: IngestionRunConfig) -> IngestionMethodRun: ...
