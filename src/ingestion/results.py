"""Results returned by method-independent ingestion runtimes."""

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional
from src.ingestion.contracts import IngestionCaseResult


@dataclass(frozen=True)
class CaseAttemptResult:
    case_id: str
    attempt: int
    succeeded: bool
    ingestion_result: Optional[IngestionCaseResult] = None
    error_type: Optional[str] = None
    error_message: Optional[str] = None
    transient: bool = False


@dataclass(frozen=True)
class CaseRunSummary:
    total_cases: int
    succeeded_cases: int
    failed_cases: int
    skipped_interactions: int
    processed_interactions: int
    metrics: Mapping[str, Any] = field(default_factory=dict)
    failed_case_ids: tuple[str, ...] = ()

    @property
    def is_complete(self) -> bool:
        return (
            self.total_cases > 0
            and self.failed_cases == 0
            and self.succeeded_cases == self.total_cases
        )

    @property
    def has_failures(self) -> bool:
        return self.failed_cases > 0

    @property
    def is_partial(self) -> bool:
        return self.succeeded_cases > 0 and self.failed_cases > 0

    @property
    def is_total_failure(self) -> bool:
        return (
            self.total_cases > 0
            and self.succeeded_cases == 0
            and self.failed_cases == self.total_cases
        )


@dataclass(frozen=True)
class LegacyCaseRunSummary:
    processed_count: int
    success_count: int
    failed_count: int
    skipped_interactions: int = 0
    processed_interactions: int = 0


def canonicalize_case_run_summary(
    value: LegacyCaseRunSummary,
) -> CaseRunSummary:
    """Transitional helper to convert legacy summary shapes to the canonical CaseRunSummary."""
    if not isinstance(value, LegacyCaseRunSummary):
        raise TypeError(f"Expected LegacyCaseRunSummary, got {type(value)}")
    return CaseRunSummary(
        total_cases=value.processed_count,
        succeeded_cases=value.success_count,
        failed_cases=value.failed_count,
        skipped_interactions=value.skipped_interactions,
        processed_interactions=value.processed_interactions,
        metrics={}
    )
