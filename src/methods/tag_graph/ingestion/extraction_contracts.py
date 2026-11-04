"""Contracts for grounded Pass 1/2 extraction and recovery."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import Any, Mapping


EXTRACTION_POLICY_VERSION = "pass12_validation_v6"
EXTRACTION_SCHEMA_VERSION = "pass12_concepts_schema_v3"
EVIDENCE_MATCHER_VERSION = "evidence_match_v7"
REPAIR_POLICY_VERSION = "pass12_repair_v10"
FAILURE_RECOVERY_POLICY_VERSION = "failed_extraction_refresh_v1"



class EvidenceStatus(Enum):
    CURRENT_SOURCE = "current_source"
    PREVIOUS_CONTEXT = "previous_context"
    WRONG_SPEAKER = "wrong_speaker"
    NOT_FOUND = "not_found"
    MALFORMED = "malformed"
    NONCONTIGUOUS = "noncontiguous"



class CandidateDisposition(Enum):
    VALID = "valid"
    SAFE_REPAIRED = "safe_repaired"
    LLM_REPAIRABLE = "llm_repairable"
    HARD_INVALID = "hard_invalid"
    RAW_DUPLICATE = "raw_duplicate"
    VALIDATED_DUPLICATE = "validated_duplicate"
    REPLACED_BY_LIST_SPLIT = "replaced_by_list_split"
    SUPERSEDED_BY_NON_MEMORY = "superseded_by_non_memory"


class RepairQuality(IntEnum):
    UNMODIFIED = 0
    HARMLESS_NORMALIZATION = 1
    SAFE_RECONSTRUCTION = 2
    LLM_REPAIR = 3


class ExtractionStatus(Enum):
    SUCCESS = "success"
    SUCCESS_EMPTY = "success_empty"
    PARTIAL_SUCCESS = "partial_success"
    PERMANENT_FAILURE = "permanent_failure"


@dataclass(frozen=True)
class EvidenceSpan:
    start: int
    end: int
    text: str


@dataclass(frozen=True)
class EvidenceMatch:
    status: EvidenceStatus
    spans: tuple[EvidenceSpan, ...] = ()
    canonical_evidence: str = ""
    normalizations: tuple[str, ...] = ()

    @property
    def grounded(self) -> bool:
        return self.status is EvidenceStatus.CURRENT_SOURCE


@dataclass
class CandidateAssessment:
    temporary_id: str
    raw_index: int
    raw: Any
    extraction_attempt: int = 1
    disposition: CandidateDisposition | None = None
    reason: str | None = None
    candidate: dict[str, str] | None = None
    repair_quality: RepairQuality = RepairQuality.UNMODIFIED
    duplicate_of: str | None = None
    evidence_match: EvidenceMatch | None = None
    type_was_missing: bool = False
    category_was_missing: bool = False
    type_issue: str | None = None
    category_issue: str | None = None


@dataclass
class NonMemoryTagAssessment:
    """Grounding result for one no-memory classification label."""

    raw_index: int
    raw: Any
    extraction_attempt: int = 1
    tag: str | None = None
    evidence: str | None = None
    evidence_match: EvidenceMatch | None = None
    reason: str | None = None

    @property
    def valid(self) -> bool:
        return (
            self.reason is None
            and self.tag is not None
            and self.evidence_match is not None
            and self.evidence_match.grounded
        )

    def as_cache_dict(self) -> dict[str, Any]:
        """Serialize the useful rejection history without caching raw output."""

        evidence_match = self.evidence_match
        return {
            "raw_index": self.raw_index,
            "extraction_attempt": self.extraction_attempt,
            "tag": self.tag,
            "evidence": self.evidence,
            "reason": self.reason,
            "evidence_status": (
                evidence_match.status.value if evidence_match is not None else None
            ),
            "canonical_evidence": (
                evidence_match.canonical_evidence
                if evidence_match is not None
                else ""
            ),
            "normalizations": (
                list(evidence_match.normalizations)
                if evidence_match is not None
                else []
            ),
        }



@dataclass
class ExtractionDiagnostics:
    raw_count: int = 0
    raw_duplicate_count: int = 0
    safe_repair_count: int = 0
    llm_repair_count: int = 0
    hard_invalid_count: int = 0
    full_retry_count: int = 0
    non_memory_tag_count: int = 0
    non_memory_labels: list[str] = field(default_factory=list)
    rejected_count: int = 0
    recovery_outcome: str | None = None
    assessments: list[CandidateAssessment] = field(default_factory=list)
    non_memory_assessments: list[NonMemoryTagAssessment] = field(default_factory=list)

    non_memory_rejected_count: int = 0

    def as_cache_dict(self) -> dict[str, Any]:
        return {
            "raw_count": self.raw_count,
            "raw_duplicate_count": self.raw_duplicate_count,
            "safe_repair_count": self.safe_repair_count,
            "llm_repair_count": self.llm_repair_count,
            "hard_invalid_count": self.hard_invalid_count,
            "full_retry_count": self.full_retry_count,
            "non_memory_tag_count": self.non_memory_tag_count,
            "non_memory_labels": list(self.non_memory_labels),
            "rejected_count": self.rejected_count,
            "recovery_outcome": self.recovery_outcome,
            "non_memory_rejected_count": self.non_memory_rejected_count,
            "non_memory_assessments": [
                assessment.as_cache_dict()
                for assessment in self.non_memory_assessments
            ],
        }


@dataclass(frozen=True)
class ExtractionResult:
    status: ExtractionStatus
    candidates: list[dict[str, str]]
    diagnostics: ExtractionDiagnostics
    non_memory_tags: list[dict[str, str]] = field(default_factory=list)
    cached: bool = False


class ExtractionFailure(ValueError):
    """Exhausted deterministic model-output failure for Pass 1 or Pass 2."""

    retryable = False
    cacheable = True

    def __init__(
        self,
        *,
        stage: str,
        reason: str,
        attempts: int,
        counts: Mapping[str, int] | None = None,
        cached: bool = False,
        retry_after_seconds: float = 0.0,
        recovery_exhausted: bool = False,
        fresh_recovery_rounds: int = 0,
    ):
        self.stage = stage
        self.reason = reason
        self.attempts = attempts
        self.counts = dict(counts or {})
        self.cached = cached
        self.retry_failure_kind = "cached_output" if cached else "model_output"
        self.retry_after_seconds = retry_after_seconds
        self.recovery_exhausted = recovery_exhausted
        self.fresh_recovery_rounds = fresh_recovery_rounds
        super().__init__(
            f"{stage} extraction failed permanently after {attempts} "
            f"attempt(s): {reason}"
        )
