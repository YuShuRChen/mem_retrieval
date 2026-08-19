"""Contracts for grounded Pass 1/2 extraction and recovery."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import Any, Mapping


EXTRACTION_POLICY_VERSION = "pass12_validation_v6"
EXTRACTION_SCHEMA_VERSION = "pass12_concepts_schema_v3"
EVIDENCE_MATCHER_VERSION = "evidence_match_v3"
REPAIR_POLICY_VERSION = "pass12_repair_v4"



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
    ):
        self.stage = stage
        self.reason = reason
        self.attempts = attempts
        self.counts = dict(counts or {})
        super().__init__(
            f"{stage} extraction failed permanently after {attempts} "
            f"attempt(s): {reason}"
        )
