"""Contract-driven candidate validation and recovery for Passes 1 and 2."""

from __future__ import annotations

import json
import hashlib
import math
import re
import copy
from dataclasses import dataclass
from typing import Any, Callable, Iterable

from src.methods.tag_graph.ingestion.evidence import (
    PLAIN_SOURCE_FORMAT,
    match_evidence,
)
from src.methods.tag_graph.ingestion.errors import StructuralResponseError
from src.methods.tag_graph.ingestion.extraction_contracts import (
    CandidateAssessment,
    CandidateDisposition,
    EVIDENCE_MATCHER_VERSION,
    EXTRACTION_POLICY_VERSION,
    EXTRACTION_SCHEMA_VERSION,
    FAILURE_RECOVERY_POLICY_VERSION,
    EvidenceMatch,
    EvidenceStatus,
    ExtractionDiagnostics,
    ExtractionFailure,
    ExtractionResult,
    ExtractionStatus,
    NonMemoryTagAssessment,
    REPAIR_POLICY_VERSION,
    RepairQuality,
)
from src.methods.tag_graph.ingestion.stage_runner import _safe_call_cache
from src.methods.tag_graph.ingestion.validation import (
    ALLOWED_CATEGORIES,
    ALL_CONCEPT_TYPES,
    normalize_category_strict,
    normalize_concept_type_strict,
)




_MISSING = object()
_AMBIGUOUS = object()
NON_MEMORY_TAGS = frozenset({
    "closing_or_filler",
    "format_or_navigation_language",
    "generic_encouragement",
    "generic_greeting",
    "one_off_task_instruction",
    "politeness_or_acknowledgement",
    "request_or_question_only",
})

# Exact complete-source artifacts that communicate no retrievable proposition.
# This is deliberately content-based rather than case-, benchmark-, or
# model-specific. Surrounding whitespace is the only allowed normalization.
_KNOWN_EMPTY_SOURCE_ARTIFACTS = {
    "...": ("closing_or_filler", "standalone_ellipsis"),
    "EmptyMarkdownContent": (
        "format_or_navigation_language",
        "empty_markdown_content",
    ),
    "[No response, as the conversation has ended]": (
        "closing_or_filler",
        "ended_conversation_placeholder",
    ),
}

_LIST_ITEM_PREFIX_PATTERN = (
    r"[ \t]*(?:[-*+\u2022\u25aa\u25e6][ \t]+|"
    r"\(?\d{1,3}[.)\u3001:][ \t]+|[A-Za-z][.)][ \t]+)"
)
_LIST_ITEM_LINE_RE = re.compile(
    rf"^{_LIST_ITEM_PREFIX_PATTERN}",
    flags=re.MULTILINE,
)
_LIST_ITEM_PREFIX_RE = re.compile(rf"^{_LIST_ITEM_PREFIX_PATTERN}")
_OMISSION_ELLIPSIS_RE = re.compile(r"(?:\.{3,}|\u2026)")


@dataclass(frozen=True)
class AggregateRangeReconstruction:
    """One exact source range reconstructed from abbreviated model evidence."""

    original_evidence: str
    canonical_evidence: str
    fragment_spans: tuple[tuple[int, int], ...]
    block_kind: str


@dataclass
class ResponseAssessment:
    attempt: int
    explicit_empty: bool
    candidates: list[CandidateAssessment]

    @property
    def valid(self) -> list[CandidateAssessment]:
        return [
            candidate
            for candidate in self.candidates
            if candidate.disposition in {
                CandidateDisposition.VALID,
                CandidateDisposition.SAFE_REPAIRED,
            }
        ]

    @property
    def repairable(self) -> list[CandidateAssessment]:
        return [
            candidate
            for candidate in self.candidates
            if candidate.disposition is CandidateDisposition.LLM_REPAIRABLE
        ]

    @property
    def hard_invalid(self) -> list[CandidateAssessment]:
        return [
            candidate
            for candidate in self.candidates
            if candidate.disposition is CandidateDisposition.HARD_INVALID
        ]

    @property
    def substantive_count(self) -> int:
        return len(self.valid) + len(self.repairable) + len(self.hard_invalid)

    @property
    def unusable_count(self) -> int:
        return len(self.repairable) + len(self.hard_invalid)

    @property
    def unusable_rate(self) -> float:
        if self.substantive_count == 0:
            return 0.0
        return self.unusable_count / self.substantive_count

    @property
    def needs_full_retry(self) -> bool:
        return (
            not self.explicit_empty
            and self.substantive_count > 0
            and (not self.valid or self.unusable_rate > 0.5)
        )


def normalize_concepts_container(data: dict) -> list[Any]:
    """Apply only safe response-wide repairs to a concepts container."""

    if not isinstance(data, dict):
        raise StructuralResponseError("Concept response must be an object")
    if "concepts" not in data:
        raise StructuralResponseError("Concept response is missing 'concepts'")

    concepts = data.get("concepts")
    if isinstance(concepts, str):
        try:
            concepts = json.loads(concepts)
        except json.JSONDecodeError as error:
            raise StructuralResponseError(
                "Stringified concepts value is not valid JSON"
            ) from error

    if isinstance(concepts, dict):
        if not ({"type", "content", "evidence"} & set(concepts)):
            raise StructuralResponseError(
                "Concepts object is not candidate-like"
            )
        concepts = [concepts]

    if concepts is None or not isinstance(concepts, list):
        raise StructuralResponseError("Concept response requires a concepts list")
    return concepts


def _coerce_candidate_field(value) -> tuple[Any, bool]:
    """Return a normalized field and whether harmless repair was used."""

    if value is None:
        return _MISSING, False
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return _MISSING, False
        return stripped, stripped != value
    if isinstance(value, bool):
        return _MISSING, False
    if isinstance(value, (int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            return _MISSING, False
        return str(value), True
    if (
        isinstance(value, list)
        and len(value) == 1
        and isinstance(value[0], str)
    ):
        stripped = value[0].strip()
        return (stripped, True) if stripped else (_MISSING, False)
    if isinstance(value, (list, dict)):
        return _AMBIGUOUS, False
    return _MISSING, False


def _raw_duplicate_map(raw_entries: list[Any]) -> dict[int, int]:
    first_by_value: dict[str, int] = {}
    duplicates = {}
    for index, raw in enumerate(raw_entries):
        try:
            identity = json.dumps(
                raw,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
            )
        except (TypeError, ValueError):
            continue
        if identity in first_by_value:
            duplicates[index] = first_by_value[identity]
        else:
            first_by_value[identity] = index
    return duplicates


def _quality(*, harmless: bool, reconstructed: bool) -> RepairQuality:
    if reconstructed:
        return RepairQuality.SAFE_RECONSTRUCTION
    if harmless:
        return RepairQuality.HARMLESS_NORMALIZATION
    return RepairQuality.UNMODIFIED


def assess_candidate(
    assessment: CandidateAssessment,
    *,
    current_source: str,
    previous_context: str,
    wrong_speaker_source: str,
    allowed_types,
    source_format: str = PLAIN_SOURCE_FORMAT,
) -> CandidateAssessment:
    raw = assessment.raw
    if not isinstance(raw, dict):
        assessment.disposition = CandidateDisposition.HARD_INVALID
        assessment.reason = "non_object_candidate"
        return assessment

    raw_type = raw.get("type", _MISSING)
    type_was_missing = raw_type is _MISSING or raw_type is None or (
        isinstance(raw_type, str) and not raw_type.strip()
    )
    concept_type = normalize_concept_type_strict(
        None if raw_type is _MISSING else raw_type,
        allowed_types=allowed_types,
    )
    if type_was_missing:
        assessment.type_issue = "missing"
    elif concept_type is None:
        assessment.type_issue = "invalid"
    else:
        assessment.type_issue = None
    assessment.type_was_missing = type_was_missing

    raw_category = raw.get("category", _MISSING)
    category_was_missing = raw_category is _MISSING or raw_category is None or (
        isinstance(raw_category, str) and not raw_category.strip()
    )
    category_value, category_normalized = _coerce_candidate_field(
        None if raw_category is _MISSING else raw_category
    )
    if category_value in {_MISSING, _AMBIGUOUS} or category_was_missing:
        category = None
        assessment.category_issue = "missing"
    else:
        category = normalize_category_strict(category_value)
        if category is None:
            assessment.category_issue = "invalid"
        else:
            assessment.category_issue = None
            category_normalized = category_normalized or (
                category != str(category_value).strip().lower()
            )
    assessment.category_was_missing = category_was_missing

    content, content_normalized = _coerce_candidate_field(
        raw.get("content")
    )
    evidence, evidence_normalized = _coerce_candidate_field(
        raw.get("evidence")
    )
    harmless = (
        (category_normalized if category is not None else False)
        or content_normalized
        or evidence_normalized
    )
    reconstructed = False

    def _partial_candidate(**extra_fields) -> dict[str, str]:
        p = {}
        if concept_type is not None:
            p["type"] = concept_type
        if category is not None:
            p["category"] = category
        p.update(extra_fields)
        return p

    if evidence not in {_MISSING, _AMBIGUOUS}:
        evidence_match = match_evidence(
            evidence,
            current_source=current_source,
            previous_context=previous_context,
            wrong_speaker_source=wrong_speaker_source,
            source_format=source_format,
        )
        assessment.evidence_match = evidence_match
    else:
        evidence_match = None

    if evidence_match is not None and evidence_match.grounded:
        if evidence_match.canonical_evidence != evidence:
            harmless = True
        evidence = evidence_match.canonical_evidence
        if content is _MISSING:
            content = evidence
            reconstructed = True
        elif content is _AMBIGUOUS:
            assessment.disposition = CandidateDisposition.LLM_REPAIRABLE
            assessment.reason = "ambiguous_content"
            assessment.candidate = _partial_candidate(evidence=str(evidence))
            return assessment
    else:
        content_match = None
        if content not in {_MISSING, _AMBIGUOUS}:
            content_match = match_evidence(
                content,
                current_source=current_source,
                previous_context=previous_context,
                wrong_speaker_source=wrong_speaker_source,
                source_format=source_format,
            )
        if content_match is not None and content_match.grounded:
            evidence = content_match.canonical_evidence
            assessment.evidence_match = content_match
            reconstructed = True
        elif content in {_MISSING, _AMBIGUOUS}:
            assessment.disposition = CandidateDisposition.HARD_INVALID
            assessment.reason = "no_usable_content_or_evidence"
            return assessment
        elif evidence in {_MISSING, _AMBIGUOUS}:
            assessment.disposition = CandidateDisposition.LLM_REPAIRABLE
            assessment.reason = (
                "ambiguous_evidence"
                if evidence is _AMBIGUOUS
                else "missing_evidence"
            )
            assessment.candidate = _partial_candidate(content=str(content))
            return assessment
        else:
            if evidence_match is not None and evidence_match.status is EvidenceStatus.NONCONTIGUOUS:
                assessment.disposition = CandidateDisposition.LLM_REPAIRABLE
                assessment.reason = "noncontiguous_evidence"
                assessment.candidate = _partial_candidate(content=str(content))
                return assessment

            reason = {
                EvidenceStatus.PREVIOUS_CONTEXT: "previous_context_leak",
                EvidenceStatus.WRONG_SPEAKER: "wrong_speaker_leak",
                EvidenceStatus.MALFORMED: "malformed_evidence",
                EvidenceStatus.NONCONTIGUOUS: "noncontiguous_evidence",
            }.get(
                evidence_match.status if evidence_match else None,
                "evidence_not_found",
            )
            assessment.reason = reason
            if reason == "evidence_not_found":
                assessment.disposition = CandidateDisposition.LLM_REPAIRABLE
                assessment.candidate = _partial_candidate(
                    content=str(content),
                )
            else:
                assessment.disposition = CandidateDisposition.HARD_INVALID
            return assessment

    assessment.candidate = _partial_candidate(
        content=str(content),
        evidence=str(evidence),
    )

    assessment.repair_quality = _quality(
        harmless=harmless,
        reconstructed=reconstructed,
    )
    assessment.disposition = (
        CandidateDisposition.SAFE_REPAIRED
        if assessment.repair_quality is not RepairQuality.UNMODIFIED
        else CandidateDisposition.VALID
    )
    return assessment


def assess_response(
    raw_entries: list[Any],
    *,
    attempt: int,
    current_source: str,
    previous_context: str = "",
    wrong_speaker_source: str = "",
    allowed_types=None,
    source_format: str = PLAIN_SOURCE_FORMAT,
) -> ResponseAssessment:
    duplicate_map = _raw_duplicate_map(raw_entries)
    assessments = []
    for index, raw in enumerate(raw_entries):
        assessment = CandidateAssessment(
            temporary_id=f"a{attempt}_r{index + 1}",
            raw_index=index,
            raw=raw,
            extraction_attempt=attempt,
        )
        if index in duplicate_map:
            assessment.disposition = CandidateDisposition.RAW_DUPLICATE
            assessment.reason = "raw_duplicate"
            assessment.duplicate_of = (
                f"a{attempt}_r{duplicate_map[index] + 1}"
            )
        else:
            assess_candidate(
                assessment,
                current_source=current_source,
                previous_context=previous_context,
                wrong_speaker_source=wrong_speaker_source,
                allowed_types=allowed_types,
                source_format=source_format,
            )
        assessments.append(assessment)
    return ResponseAssessment(
        attempt=attempt,
        explicit_empty=not raw_entries,
        candidates=assessments,
    )


def _normalized_identity(candidate: dict[str, str]) -> tuple[str, str]:
    def normalized(value: str) -> str:
        return re.sub(r"\s+", " ", value).strip().casefold()

    return normalized(candidate["content"]), normalized(candidate["evidence"])


def deduplicate_validated(
    assessments: Iterable[CandidateAssessment],
) -> list[CandidateAssessment]:
    """Deduplicate grounded candidates using deterministic provenance quality."""

    groups: dict[tuple[str, str], list[CandidateAssessment]] = {}
    group_order: list[tuple[str, str]] = []
    for assessment in assessments:
        if assessment.candidate is None or assessment.disposition not in {
            CandidateDisposition.VALID,
            CandidateDisposition.SAFE_REPAIRED,
        }:
            continue
        identity = _normalized_identity(assessment.candidate)
        if identity not in groups:
            groups[identity] = []
            group_order.append(identity)
        groups[identity].append(assessment)

    winners = []
    for identity in group_order:
        candidates = groups[identity]
        winner = min(
            candidates,
            key=lambda item: (
                int(item.repair_quality),
                item.type_issue is not None,
                item.category_issue is not None,
                item.extraction_attempt,
                item.raw_index,
            ),

        )
        winners.append(winner)
        for candidate in candidates:
            if candidate is winner:
                continue
            candidate.disposition = CandidateDisposition.VALIDATED_DUPLICATE
            candidate.duplicate_of = winner.temporary_id
    return winners


def _grounded_span_signature(
    evidence_match: EvidenceMatch | None,
) -> tuple[tuple[int, int], ...] | None:
    """Return an exact current-source span identity for authority checks."""

    if (
        evidence_match is None
        or not evidence_match.grounded
        or not evidence_match.spans
    ):
        return None
    return tuple((span.start, span.end) for span in evidence_match.spans)


def _apply_exact_span_non_memory_authority(
    candidates: Iterable[CandidateAssessment],
    non_memory_assessments: Iterable[NonMemoryTagAssessment],
) -> tuple[list[CandidateAssessment], list[CandidateAssessment]]:
    """Let a grounded no-memory label supersede only its exact source span.

    This resolves contradictory model output without suppressing concepts from
    any other part of a mixed-content turn.
    """

    classified_spans = {
        signature
        for item in non_memory_assessments
        if item.valid
        for signature in [_grounded_span_signature(item.evidence_match)]
        if signature is not None
    }
    retained: list[CandidateAssessment] = []
    superseded: list[CandidateAssessment] = []
    for candidate in candidates:
        signature = _grounded_span_signature(candidate.evidence_match)
        if signature is not None and signature in classified_spans:
            candidate.disposition = CandidateDisposition.SUPERSEDED_BY_NON_MEMORY
            candidate.reason = "exact_span_non_memory_authority"
            superseded.append(candidate)
        else:
            retained.append(candidate)
    return retained, superseded


def assess_non_memory_tags(
    data: dict,
    *,
    current_source: str,
    attempt: int = 1,
    source_format: str = PLAIN_SOURCE_FORMAT,
) -> tuple[list[dict[str, str]], list[NonMemoryTagAssessment]]:
    """Assess no-memory labels without discarding otherwise grounded work.

    A malformed top-level response remains structural.  Individual labels are
    deliberately recoverable: one bad quote must not invalidate valid concept
    candidates emitted in the same response.
    """

    raw_tags = data.get("non_memory_tags", [])
    if not isinstance(raw_tags, list):
        raise StructuralResponseError("non_memory_tags must be a list")

    normalized: list[dict[str, str]] = []
    assessments: list[NonMemoryTagAssessment] = []
    seen: set[tuple[str, str]] = set()
    for index, raw in enumerate(raw_tags):
        assessment = NonMemoryTagAssessment(
            raw_index=index,
            raw=raw,
            extraction_attempt=attempt,
        )
        if not isinstance(raw, dict):
            assessment.reason = "non_object_non_memory_tag"
            assessments.append(assessment)
            continue
        tag = raw.get("tag")
        evidence = raw.get("evidence")
        if not isinstance(tag, str) or not isinstance(evidence, str):
            assessment.reason = "non_memory_tag_requires_strings"
            assessments.append(assessment)
            continue
        tag = tag.strip().lower()
        evidence = evidence.strip()
        assessment.tag = tag or None
        assessment.evidence = evidence or None
        if tag not in NON_MEMORY_TAGS:
            assessment.reason = "unsupported_non_memory_tag"
            assessments.append(assessment)
            continue
        evidence_match = match_evidence(
            evidence,
            current_source=current_source,
            source_format=source_format,
        )
        assessment.evidence_match = evidence_match
        if not evidence_match.grounded:
            assessment.reason = f"non_memory_evidence_{evidence_match.status.value}"
            assessments.append(assessment)
            continue
        identity = (tag, evidence_match.canonical_evidence.casefold())
        if identity in seen:
            assessment.reason = "duplicate_non_memory_tag"
            assessments.append(assessment)
            continue
        seen.add(identity)
        normalized.append({
            "tag": tag,
            "evidence": evidence_match.canonical_evidence,
        })
        assessments.append(assessment)
    return normalized, assessments


def _salvage_truncated_empty_extraction(
    raw_response: str,
    *,
    current_source: str,
    attempt: int,
    source_format: str = PLAIN_SOURCE_FORMAT,
) -> tuple[list[dict[str, str]], list[NonMemoryTagAssessment]] | None:
    """Recover complete grounded labels from one narrowly safe truncation.

    This is intentionally not a general partial-JSON repair.  It accepts only
    the normal extraction key order, a fully decoded empty ``concepts`` array,
    and at least one fully decoded non-memory label.  An incomplete trailing
    label is discarded, while every completed label is passed through the
    ordinary grounding validator.
    """

    if not isinstance(raw_response, str):
        return None
    text = raw_response.lstrip()
    fence = re.match(r"```(?:json)?\s*", text, flags=re.IGNORECASE)
    if fence is not None:
        text = text[fence.end():].lstrip()

    decoder = json.JSONDecoder()

    def skip_whitespace(index: int) -> int:
        while index < len(text) and text[index].isspace():
            index += 1
        return index

    def decode_at(index: int):
        index = skip_whitespace(index)
        return decoder.raw_decode(text, index)

    try:
        index = skip_whitespace(0)
        if index >= len(text) or text[index] != "{":
            return None
        index += 1

        key, index = decode_at(index)
        if key != "concepts":
            return None
        index = skip_whitespace(index)
        if index >= len(text) or text[index] != ":":
            return None
        concepts, index = decode_at(index + 1)
        if concepts != []:
            return None

        index = skip_whitespace(index)
        if index >= len(text) or text[index] != ",":
            return None
        key, index = decode_at(index + 1)
        if key != "non_memory_tags":
            return None
        index = skip_whitespace(index)
        if index >= len(text) or text[index] != ":":
            return None
        index = skip_whitespace(index + 1)
        if index >= len(text) or text[index] != "[":
            return None
        index += 1
    except (json.JSONDecodeError, TypeError, ValueError):
        return None

    completed: list[dict[str, Any]] = []
    while True:
        index = skip_whitespace(index)
        if index >= len(text):
            break
        if text[index] == "]":
            break
        try:
            item, next_index = decoder.raw_decode(text, index)
        except json.JSONDecodeError:
            # Only a JSON-object prefix is consistent with a trailing label
            # cut off by the provider's output-token limit.
            if completed and text[index] == "{":
                break
            return None
        if not isinstance(item, dict):
            return None
        completed.append(item)
        index = skip_whitespace(next_index)
        if index >= len(text):
            break
        if text[index] == ",":
            index += 1
            continue
        if text[index] == "]":
            break
        return None

    if not completed:
        return None
    normalized, assessments = assess_non_memory_tags(
        {"non_memory_tags": completed},
        current_source=current_source,
        attempt=attempt,
        source_format=source_format,
    )
    if not normalized:
        return None
    return normalized, assessments


def _concepts_response_validator(current_source: str):
    def validator(data: dict, soft: bool = False) -> None:
        del soft
        data["concepts"] = normalize_concepts_container(data)
        raw_tags = data.get("non_memory_tags", [])
        if not isinstance(raw_tags, list):
            raise StructuralResponseError("non_memory_tags must be a list")
        # Grounding is intentionally deferred until candidate assessment so a
        # single invalid label cannot erase valid concepts in this response.
        data["non_memory_tags"] = raw_tags
        if isinstance(data.get("_extraction"), dict):
            return
        if not data["concepts"] and not raw_tags:
            raise StructuralResponseError(
                "Extraction must classify the current source with concepts "
                "or evidence-grounded non_memory_tags"
            )

    return validator


def _known_empty_source_artifact(
    current_source: str,
    *,
    source_format: str,
) -> tuple[dict[str, str], NonMemoryTagAssessment, str] | None:
    """Classify an exact known no-content source without consulting an LLM."""

    evidence = current_source.strip()
    classification = _KNOWN_EMPTY_SOURCE_ARTIFACTS.get(evidence)
    if classification is None:
        return None
    tag, artifact_kind = classification
    evidence_match = match_evidence(
        evidence,
        current_source=current_source,
        source_format=source_format,
    )
    if not evidence_match.grounded:
        raise StructuralResponseError(
            "Known empty source artifact did not ground in its own source"
        )
    canonical_evidence = evidence_match.canonical_evidence
    return (
        {"tag": tag, "evidence": canonical_evidence},
        NonMemoryTagAssessment(
            raw_index=0,
            raw={"tag": tag, "evidence": canonical_evidence},
            extraction_attempt=0,
            tag=tag,
            evidence=canonical_evidence,
            evidence_match=evidence_match,
        ),
        artifact_kind,
    )


def _full_retry_prompt(
    base_prompt: str,
    *,
    assessment: ResponseAssessment | None,
    non_memory_assessments: Iterable[NonMemoryTagAssessment] = (),
    structural_error: StructuralResponseError | None = None,
) -> str:
    reasons: dict[str, int] = {}
    if assessment is not None:
        for candidate in assessment.repairable + assessment.hard_invalid:
            reason = candidate.reason or "unknown"
            reasons[reason] = reasons.get(reason, 0) + 1
    feedback = ", ".join(
        f"{reason}={count}" for reason, count in sorted(reasons.items())
    ) or "unusable candidate structure"
    rejected_evidence: list[str] = []
    if assessment is not None:
        for candidate in assessment.repairable + assessment.hard_invalid:
            raw = candidate.raw
            evidence = raw.get("evidence") if isinstance(raw, dict) else None
            if isinstance(evidence, str) and evidence.strip():
                rejected_evidence.append(
                    f"candidate {candidate.raw_index + 1} "
                    f"({candidate.reason or 'unknown'}): "
                    f"{json.dumps(evidence.strip(), ensure_ascii=False)}"
                )
    evidence_feedback = ""
    if rejected_evidence:
        evidence_feedback = (
            " Rejected candidate evidence was: "
            + "; ".join(rejected_evidence)
            + ". Do not repeat these quotes unless they occur verbatim in the "
            "designated current source."
        )
    rejected_labels = [
        item for item in non_memory_assessments if not item.valid
    ]
    label_feedback = ""
    if rejected_labels:
        details = "; ".join(
            (
                f"label {item.raw_index + 1}: {item.reason}; rejected evidence="
                f"{json.dumps(item.evidence, ensure_ascii=False)}"
            )
            for item in rejected_labels
        )
        label_feedback = (
            " The previous non-memory labels were rejected ("
            f"{details})."
        )
    structural_feedback = (
        f" The previous response failed structural validation: {structural_error}."
        if structural_error is not None
        else ""
    )
    return (
        f"{base_prompt}\n\n"
        "### Validation feedback\n\n"
        "The previous response contained too many unusable candidates "
        f"({feedback}).{evidence_feedback}{label_feedback}{structural_feedback} Re-extract the complete concept set from the "
        "designated current source. Copy every evidence value from that "
        "source exactly. Do not copy evidence from context or the other "
        "speaker. Classify source text without a retrieval concept using "
        "evidence-grounded non_memory_tags; never return both arrays empty."
    )


def _repair_prompt(
    *,
    current_source: str,
    candidates: list[CandidateAssessment],
) -> str:
    payload = []
    for candidate in candidates:
        requested_field = (
            "content"
            if candidate.reason == "ambiguous_content"
            else "evidence"
        )
        entry = {
            "repair_id": candidate.temporary_id,
            "requested_field": requested_field,
            "validation_reason": candidate.reason,
            **(candidate.candidate or {}),
        }
        raw_evidence = (
            candidate.raw.get("evidence")
            if isinstance(candidate.raw, dict)
            else None
        )
        if requested_field == "evidence" and isinstance(raw_evidence, str):
            entry["rejected_evidence"] = raw_evidence
        payload.append(entry)
    return (
        "Repair only the requested field for every supplied candidate. "
        "Do not add, remove, merge, or rewrite any frozen field. Evidence "
        "must be one exact contiguous span copied from the designated current "
        "source below. A rejected_evidence value is diagnostic context only; "
        "do not repeat it unless that exact text occurs in the current source. "
        "Return "
        "strict JSON with one result per repair_id using either "
        "{\"repair_id\":\"r1\",\"status\":\"repaired\","
        "\"evidence\":\"exact quote\"} (or content when requested) or "
        "{\"repair_id\":\"r1\",\"status\":\"unsupported\"}.\n\n"
        f"Current source:\n{current_source}\n\n"
        f"Candidates:\n{json.dumps(payload, ensure_ascii=False)}\n\n"
        "Return only: {\"repairs\": [...]}"
    )


def _repair_validator(
    requested: dict[str, str],
) -> Callable[[dict, bool], None]:
    def validator(data: dict, soft: bool = False) -> None:
        del soft
        repairs = data.get("repairs") if isinstance(data, dict) else None
        if not isinstance(repairs, list):
            raise StructuralResponseError("Repair response requires a repairs list")
        seen: set[str] = set()
        for repair in repairs:
            if not isinstance(repair, dict):
                raise StructuralResponseError("Repair entry must be an object")
            repair_id = str(repair.get("repair_id", "")).strip()
            if repair_id not in requested or repair_id in seen:
                raise StructuralResponseError(
                    f"Unknown or duplicate repair ID: {repair_id!r}"
                )
            seen.add(repair_id)
            status = repair.get("status")
            field = requested[repair_id]
            allowed_keys = {"repair_id", "status"}
            if status == "repaired":
                allowed_keys.add(field)
                value = repair.get(field)
                if not isinstance(value, str) or not value.strip():
                    raise StructuralResponseError(
                        f"Repaired {repair_id} requires nonempty {field}"
                    )
            elif status != "unsupported":
                raise StructuralResponseError(
                    f"Invalid repair status for {repair_id}: {status!r}"
                )
            if set(repair) - allowed_keys:
                raise StructuralResponseError(
                    f"Repair {repair_id} modified or added frozen fields"
                )
        missing = set(requested) - seen
        if missing:
            raise StructuralResponseError(
                f"Repair response omitted IDs: {sorted(missing)}"
            )

    return validator


def _structured_list_item_spans(source: str) -> tuple[tuple[int, int], ...]:
    """Return source spans for explicitly marked list-item lines.

    This deliberately recognizes structure, not list semantics. Recovery must
    not be enabled merely because prose happens to contain several sentences.
    """

    spans: list[tuple[int, int]] = []
    for match in _LIST_ITEM_LINE_RE.finditer(source):
        line_end = source.find("\n", match.end())
        if line_end < 0:
            line_end = len(source)
        spans.append((match.start(), line_end))
    return tuple(spans)


def _unique_literal_fragment_span(
    source: str,
    fragment: str,
) -> tuple[int, int] | None:
    """Locate one exact fragment, rejecting ambiguous or token-part matches."""

    literal = fragment.strip()
    if not literal or not re.search(r"\w", literal, flags=re.UNICODE):
        return None
    matches: list[tuple[int, int]] = []
    position = 0
    while True:
        start = source.find(literal, position)
        if start < 0:
            break
        end = start + len(literal)
        left_ok = not (
            literal[0].isalnum()
            and start > 0
            and (source[start - 1].isalnum() or source[start - 1] == "_")
        )
        right_ok = not (
            literal[-1].isalnum()
            and end < len(source)
            and (source[end].isalnum() or source[end] == "_")
        )
        if left_ok and right_ok:
            matches.append((start, end))
        position = start + 1
    return matches[0] if len(matches) == 1 else None


def _containing_list_item(
    span: tuple[int, int],
    item_spans: tuple[tuple[int, int], ...],
) -> int | None:
    for index, (start, end) in enumerate(item_spans):
        if start <= span[0] and span[1] <= end:
            return index
    return None


def _coherent_reconstruction_block(
    source: str,
    fragment_spans: tuple[tuple[int, int], ...],
) -> str | None:
    """Require one structured list block or one ordinary paragraph."""

    item_spans = _structured_list_item_spans(source)
    first_item = _containing_list_item(fragment_spans[0], item_spans)
    last_item = _containing_list_item(fragment_spans[-1], item_spans)
    if first_item is not None and last_item is not None and first_item <= last_item:
        block = source[item_spans[first_item][0] : item_spans[last_item][1]]
        lines = [line for line in block.splitlines() if line.strip()]
        if lines and all(
            _LIST_ITEM_PREFIX_RE.match(line) or line[:1].isspace()
            for line in lines
        ):
            return "structured_list"

    between = source[fragment_spans[0][0] : fragment_spans[-1][1]]
    if not re.search(r"\n[ \t]*\n", between):
        return "paragraph"
    return None


def _reconstruct_aggregate_range(
    candidate: CandidateAssessment,
    *,
    current_source: str,
) -> AggregateRangeReconstruction | None:
    raw_evidence = (
        candidate.raw.get("evidence")
        if isinstance(candidate.raw, dict)
        else None
    )
    if not isinstance(raw_evidence, str) or not _OMISSION_ELLIPSIS_RE.search(raw_evidence):
        return None
    fragments = [
        fragment.strip()
        for fragment in _OMISSION_ELLIPSIS_RE.split(raw_evidence)
    ]
    if len(fragments) < 2 or any(not fragment for fragment in fragments):
        return None
    spans: list[tuple[int, int]] = []
    for fragment in fragments:
        span = _unique_literal_fragment_span(current_source, fragment)
        if span is None or (spans and span[0] < spans[-1][1]):
            return None
        spans.append(span)
    fragment_spans = tuple(spans)
    block_kind = _coherent_reconstruction_block(current_source, fragment_spans)
    if block_kind is None:
        return None
    start = fragment_spans[0][0]
    end = fragment_spans[-1][1]
    return AggregateRangeReconstruction(
        original_evidence=raw_evidence.strip(),
        canonical_evidence=current_source[start:end],
        fragment_spans=fragment_spans,
        block_kind=block_kind,
    )


def _aggregate_support_prompt(
    candidates: list[CandidateAssessment],
    reconstructions: dict[str, AggregateRangeReconstruction],
) -> str:
    payload = []
    for candidate in candidates:
        reconstruction = reconstructions[candidate.temporary_id]
        payload.append({
            "repair_id": candidate.temporary_id,
            "type": (candidate.candidate or {}).get("type"),
            "category": (candidate.candidate or {}).get("category"),
            "content": (candidate.candidate or {}).get("content"),
            "original_abbreviated_evidence": reconstruction.original_evidence,
            "complete_exact_evidence": reconstruction.canonical_evidence,
            "source_block_kind": reconstruction.block_kind,
        })
    return (
        "Verify whether each unchanged aggregate concept is fully supported by "
        "its complete exact source evidence. The original evidence used an "
        "ellipsis as a formatting omission; Python reconstructed the literal "
        "source range between uniquely matched ordered fragments. Judge only "
        "semantic support. Every substantive assertion, relationship, negation, "
        "quantity, condition, and scope in content must follow from the complete "
        "evidence without outside knowledge. Relatedness is not enough.\n\n"
        "Do not rewrite, split, broaden, narrow, or repair content. Return exactly "
        "one result per repair_id with status supported or unsupported.\n\n"
        "Return only strict JSON: "
        "{\"supports\":[{\"repair_id\":\"r1\","
        "\"status\":\"supported\"}]}\n\n"
        f"Candidates:\n{json.dumps(payload, ensure_ascii=False)}"
    )


def _aggregate_support_validator(
    requested_ids: set[str],
) -> Callable[[dict, bool], None]:
    def validator(data: dict, soft: bool = False) -> None:
        del soft
        supports = data.get("supports") if isinstance(data, dict) else None
        if not isinstance(supports, list):
            raise StructuralResponseError(
                "Aggregate support response requires a supports list"
            )
        seen: set[str] = set()
        for support in supports:
            if not isinstance(support, dict) or set(support) != {"repair_id", "status"}:
                raise StructuralResponseError("Malformed aggregate support entry")
            repair_id = str(support.get("repair_id", "")).strip()
            if repair_id not in requested_ids or repair_id in seen:
                raise StructuralResponseError(
                    f"Unknown or duplicate aggregate support ID: {repair_id!r}"
                )
            seen.add(repair_id)
            if support.get("status") not in {"supported", "unsupported"}:
                raise StructuralResponseError(
                    f"Invalid aggregate support status for {repair_id}"
                )
        if seen != requested_ids:
            raise StructuralResponseError(
                f"Aggregate support response omitted IDs: {sorted(requested_ids - seen)}"
            )

    return validator


def _apply_aggregate_supports(
    candidates: list[CandidateAssessment],
    reconstructions: dict[str, AggregateRangeReconstruction],
    supports: list[dict],
    *,
    current_source: str,
    previous_context: str,
    wrong_speaker_source: str,
    allowed_types,
    source_format: str,
) -> list[CandidateAssessment]:
    """Accept only semantically supported, exactly grounded aggregate ranges."""

    support_by_id = {
        str(item["repair_id"]): item["status"] for item in supports
    }
    recovered: list[CandidateAssessment] = []
    for original in candidates:
        if support_by_id[original.temporary_id] != "supported":
            continue
        reconstruction = reconstructions[original.temporary_id]
        raw = dict(original.candidate or {})
        raw["evidence"] = reconstruction.canonical_evidence
        reassessed = CandidateAssessment(
            temporary_id=original.temporary_id,
            raw_index=original.raw_index,
            raw=raw,
            extraction_attempt=original.extraction_attempt,
        )
        assess_candidate(
            reassessed,
            current_source=current_source,
            previous_context=previous_context,
            wrong_speaker_source=wrong_speaker_source,
            allowed_types=allowed_types,
            source_format=source_format,
        )
        if reassessed.disposition not in {
            CandidateDisposition.VALID,
            CandidateDisposition.SAFE_REPAIRED,
        }:
            continue
        original.candidate = dict(reassessed.candidate or {})
        original.candidate["_aggregate_range_reconstruction"] = True
        original.evidence_match = reassessed.evidence_match
        original.disposition = CandidateDisposition.SAFE_REPAIRED
        original.repair_quality = RepairQuality.LLM_REPAIR
        original.reason = "aggregate_range_reconstructed"
        recovered.append(original)
    return recovered


def _classification_repair_prompt(
    candidates: list[CandidateAssessment],
    *,
    field: str,
    allowed_values,
) -> str:
    allowed = sorted(set(allowed_values))
    plural = "categories" if field == "category" else f"{field}s"
    payload = []
    for item in candidates:
        entry = {
            "repair_id": item.temporary_id,
            "content": item.candidate["content"],
            "evidence": item.candidate["evidence"],
        }
        if field != "type" and item.type_issue is None and "type" in item.candidate:
            entry["type"] = item.candidate["type"]
        if field != "category" and item.category_issue is None and "category" in item.candidate:
            entry["category"] = item.candidate["category"]
        payload.append(entry)
    return (
        f"Assign exactly one allowed semantic {field} to every grounded candidate. "
        "Do not alter content or evidence, and do not add, remove, or merge "
        "candidates. Return only strict JSON as "
        f"{{\"{plural}\":[{{\"repair_id\":\"r1\","
        f"\"{field}\":\"{allowed[0]}\"}}]}}.\n\n"
        f"Allowed {plural}: {json.dumps(allowed)}\n"
        f"Candidates: {json.dumps(payload, ensure_ascii=False)}"
    )


def _classification_repair_validator(
    requested_ids: set[str],
    *,
    field: str,
    allowed_values,
) -> Callable[[dict, bool], None]:
    plural = "categories" if field == "category" else f"{field}s"
    allowed_set = set(allowed_values)

    def validator(data: dict, soft: bool = False) -> None:
        del soft
        entries = data.get(plural) if isinstance(data, dict) else None
        if not isinstance(entries, list):
            raise StructuralResponseError(
                f"{field.title()} repair requires a {plural} list"
            )
        seen: set[str] = set()
        for entry in entries:
            if not isinstance(entry, dict) or set(entry) != {"repair_id", field}:
                raise StructuralResponseError(
                    f"Malformed {field} repair entry"
                )
            repair_id = str(entry["repair_id"]).strip()
            if repair_id not in requested_ids or repair_id in seen:
                raise StructuralResponseError(
                    f"Unknown or duplicate {field} repair ID: {repair_id!r}"
                )
            raw_val = entry[field]
            if field == "type":
                normalized = normalize_concept_type_strict(
                    raw_val,
                    allowed_types=allowed_set,
                )
                if normalized is None:
                    raise StructuralResponseError(
                        f"Unsupported repaired type: {raw_val!r}"
                    )
                entry["type"] = normalized
            else:
                normalized = normalize_category_strict(raw_val)
                if normalized is None:
                    raise StructuralResponseError(
                        f"Unsupported repaired category: {raw_val!r}"
                    )
                entry["category"] = normalized
            seen.add(repair_id)
        if seen != requested_ids:
            raise StructuralResponseError(
                f"Missing repair IDs in {plural} response: {requested_ids - seen}"
            )

    return validator


def _apply_repairs(
    repairable: list[CandidateAssessment],
    repairs: list[dict],
    *,
    current_source: str,
    previous_context: str,
    wrong_speaker_source: str,
    allowed_types,
    source_format: str = PLAIN_SOURCE_FORMAT,
) -> list[CandidateAssessment]:
    by_id = {str(item["repair_id"]): item for item in repairs}
    recovered: list[CandidateAssessment] = []
    for original in repairable:
        repair = by_id[original.temporary_id]
        if repair["status"] == "unsupported":
            original.disposition = CandidateDisposition.HARD_INVALID
            continue
        raw = dict(original.candidate or {})
        field = "content" if original.reason == "ambiguous_content" else "evidence"
        raw[field] = repair[field]
        repaired = CandidateAssessment(
            temporary_id=original.temporary_id,
            raw_index=original.raw_index,
            raw=raw,
            extraction_attempt=original.extraction_attempt,
        )
        assess_candidate(
            repaired,
            current_source=current_source,
            previous_context=previous_context,
            wrong_speaker_source=wrong_speaker_source,
            allowed_types=allowed_types,
            source_format=source_format,
        )
        if repaired.disposition in {
            CandidateDisposition.VALID,
            CandidateDisposition.SAFE_REPAIRED,
        }:
            original.raw = raw
            original.candidate = repaired.candidate
            original.evidence_match = repaired.evidence_match
            original.disposition = CandidateDisposition.SAFE_REPAIRED
            original.repair_quality = RepairQuality.LLM_REPAIR
            original.reason = "llm_repaired"
            recovered.append(original)
        else:
            original.raw = raw
            original.evidence_match = repaired.evidence_match
            original.disposition = CandidateDisposition.HARD_INVALID
            original.reason = repaired.reason or "invalid_llm_repair"
    return recovered


def _diagnostics_for(
    assessments: list[CandidateAssessment],
    *,
    full_retry_count: int,
    recovery_outcome: str | None,
    non_memory_tags: list[dict[str, str]] | None = None,
    non_memory_assessments: list[NonMemoryTagAssessment] | None = None,
) -> ExtractionDiagnostics:
    non_memory_tags = non_memory_tags or []
    diagnostics = ExtractionDiagnostics(
        raw_count=len(assessments),
        raw_duplicate_count=sum(
            item.disposition is CandidateDisposition.RAW_DUPLICATE
            for item in assessments
        ),
        safe_repair_count=sum(
            item.repair_quality in {
                RepairQuality.HARMLESS_NORMALIZATION,
                RepairQuality.SAFE_RECONSTRUCTION,
            }
            for item in assessments
        ),
        llm_repair_count=sum(
            item.repair_quality is RepairQuality.LLM_REPAIR
            for item in assessments
        ),
        hard_invalid_count=sum(
            item.disposition is CandidateDisposition.HARD_INVALID
            for item in assessments
        ),
        full_retry_count=full_retry_count,
        non_memory_tag_count=len(non_memory_tags),
        non_memory_labels=[item["tag"] for item in non_memory_tags],
        recovery_outcome=recovery_outcome,
        assessments=assessments,
        non_memory_assessments=list(non_memory_assessments or []),
        non_memory_rejected_count=sum(
            not item.valid for item in (non_memory_assessments or [])
        ),
    )
    diagnostics.rejected_count = diagnostics.hard_invalid_count
    return diagnostics


def _cache_envelope(
    *,
    status: ExtractionStatus,
    source_hash: str,
    candidates: list[dict[str, str]],
    non_memory_tags: list[dict[str, str]],
    diagnostics: ExtractionDiagnostics,
    reason: str | None = None,
    attempts: int | None = None,
    failure_recovery: dict | None = None,
) -> dict:
    metadata: dict[str, Any] = {
        "status": status.value,
        "policy_version": EXTRACTION_POLICY_VERSION,
        "schema_version": EXTRACTION_SCHEMA_VERSION,
        "evidence_matcher_version": EVIDENCE_MATCHER_VERSION,
        "repair_policy_version": REPAIR_POLICY_VERSION,
        "source_hash": source_hash,
        "diagnostics": diagnostics.as_cache_dict(),
    }
    if reason is not None:
        metadata["reason"] = reason
    if attempts is not None:
        metadata["attempts"] = attempts
    if failure_recovery is not None:
        metadata["failure_recovery"] = copy.deepcopy(failure_recovery)
    return {
        "concepts": candidates,
        "non_memory_tags": non_memory_tags,
        "_extraction": metadata,
    }


def _write_final_cache(
    runner,
    *,
    prompt: str,
    cache_stage: str,
    envelope: dict,
) -> None:
    text = json.dumps(envelope, ensure_ascii=False)
    get_method = getattr(runner.cache, "get", None)
    update_method = getattr(runner.cache, "update_text", None)
    if envelope["_extraction"].get("failure_recovery") is not None:
        # Recovery accounting is functional state, not best-effort cache
        # cleanup. Use the atomic writer, which propagates write failures,
        # rather than update_text's legacy best-effort behavior.
        previous = (
            _safe_call_cache(get_method, prompt, stage=cache_stage)
            if get_method is not None else None
        )
        _safe_call_cache(
            runner.cache.put, prompt, text=text, stage=cache_stage,
            date=getattr(previous, "date", None),
            prompt_tokens=getattr(previous, "prompt_tokens", None),
            completion_tokens=getattr(previous, "completion_tokens", None),
        )
        return
    if get_method is not None and update_method is not None:
        cached = _safe_call_cache(
            get_method,
            prompt,
            stage=cache_stage,
        )
        if cached is not None:
            _safe_call_cache(
                update_method,
                prompt,
                text,
                stage=cache_stage,
            )
            return
    _safe_call_cache(
        runner.cache.put,
        prompt,
        text=text,
        date=None,
        prompt_tokens=None,
        completion_tokens=None,
        stage=cache_stage,
    )


def _record_diagnostic(
    runner,
    *,
    pass_identity: str,
    attempt: int,
    kind: str,
    payload: dict,
) -> None:
    recorder = getattr(
        getattr(runner, "artifact_writer", None),
        "save_extraction_diagnostic",
        None,
    )
    if recorder is None:
        return
    try:
        recorder(
            pass_identity=pass_identity,
            attempt=attempt,
            kind=kind,
            payload=payload,
        )
    except Exception as error:
        runner.log_fn(
            "  [WARNING] Failed to write extraction diagnostic: "
            f"{error}"
        )


def _assessment_diagnostic(
    assessment: ResponseAssessment,
    *,
    response: str,
) -> dict:
    return {
        "raw_response": response,
        "explicit_empty": assessment.explicit_empty,
        "unusable_rate": assessment.unusable_rate,
        "candidates": [
            {
                "temporary_id": item.temporary_id,
                "raw_index": item.raw_index,
                "disposition": (
                    item.disposition.value if item.disposition else None
                ),
                "reason": item.reason,
                "repair_quality": int(item.repair_quality),
                "duplicate_of": item.duplicate_of,
                "evidence_status": (
                    item.evidence_match.status.value
                    if item.evidence_match else None
                ),
            }
            for item in assessment.candidates
        ],
    }


def _cached_response_has_exact_evidence_conflict(data: dict) -> bool:
    """Whether a legacy success needs the v7 classification-authority rule."""

    concepts = data.get("concepts")
    non_memory_tags = data.get("non_memory_tags")
    if not isinstance(concepts, list) or not isinstance(non_memory_tags, list):
        return False
    concept_evidence = {
        item.get("evidence")
        for item in concepts
        if isinstance(item, dict) and isinstance(item.get("evidence"), str)
    }
    label_evidence = {
        item.get("evidence")
        for item in non_memory_tags
        if isinstance(item, dict) and isinstance(item.get("evidence"), str)
    }
    return bool(concept_evidence & label_evidence)


def _prepare_failed_extraction_refresh(
    runner, *, data: dict, failure: ExtractionFailure,
    prompt: str, cache_stage: str, pass_identity: str,
) -> dict:
    """Reserve a bounded fresh round without deleting its durable failure state.

    A pending round survives provider failures and process restarts. Only a
    completed extraction consumes a round, so outages cannot exhaust this
    model-output budget. The base failure stays on disk during live calls.
    """
    metadata = data["_extraction"]
    state = copy.deepcopy(metadata.get("failure_recovery"))
    if not isinstance(state, dict) or state.get("policy_version") != FAILURE_RECOVERY_POLICY_VERSION:
        state = {
            "policy_version": FAILURE_RECOVERY_POLICY_VERSION,
            "completed_fresh_rounds": 0,
            "pending_round": False,
            "retry_at": 0.0,
            "previous_failures": [],
        }
    completed = state.get("completed_fresh_rounds")
    retry_at = state.get("retry_at")
    if (
        type(completed) is not int or completed < 0
        or type(state.get("pending_round")) is not bool
        or not isinstance(state.get("previous_failures"), list)
        or isinstance(retry_at, bool) or not isinstance(retry_at, (int, float))
        or not math.isfinite(retry_at) or retry_at < 0
    ):
        raise ValueError("Invalid cached extraction recovery state")
    failure.fresh_recovery_rounds = completed
    if completed >= runner.extraction_recovery_rounds:
        failure.recovery_exhausted = True
        raise failure
    now = runner.clock_fn()
    if retry_at > now:
        failure.retry_after_seconds = retry_at - now
        runner.log_fn(
            f"  [EXTRACTION CACHED FAILURE] pass={pass_identity} "
            f"fresh_rounds={completed}/{runner.extraction_recovery_rounds} "
            f"retry_after_seconds={failure.retry_after_seconds:.3f}"
        )
        raise failure
    if not state["pending_round"]:
        state["previous_failures"].append({
            key: copy.deepcopy(value) for key, value in metadata.items()
            if key != "failure_recovery"
        })
    state["pending_round"] = True
    state["retry_at"] = now + runner.extraction_recovery_cooldown_seconds
    reserved = copy.deepcopy(data)
    reserved["_extraction"]["failure_recovery"] = state
    _write_final_cache(runner, prompt=prompt, cache_stage=cache_stage, envelope=reserved)
    _record_diagnostic(
        runner, pass_identity=pass_identity, attempt=completed + 1,
        kind="cached_failure_refresh",
        payload={"previous_failure": metadata, "failure_recovery": state},
    )
    runner.log_fn(
        f"  [EXTRACTION FRESH RECOVERY] pass={pass_identity} "
        f"round={completed + 1}/{runner.extraction_recovery_rounds}"
    )
    return state


def _result_from_cached_envelope(
    data: dict,
    *,
    pass_identity: str,
    source_hash: str,
) -> ExtractionResult | None:
    metadata = data.get("_extraction") if isinstance(data, dict) else None
    if not isinstance(metadata, dict):
        return None
    if (
        metadata.get("policy_version") != EXTRACTION_POLICY_VERSION
        or metadata.get("schema_version") != EXTRACTION_SCHEMA_VERSION
        or metadata.get("source_hash") != source_hash
    ):
        return None
    status = ExtractionStatus(metadata["status"])
    policy_pair = (
        metadata.get("evidence_matcher_version"),
        metadata.get("repair_policy_version"),
    )
    exact_policy = policy_pair == (
        EVIDENCE_MATCHER_VERSION,
        REPAIR_POLICY_VERSION,
    )
    # v6 adds source-scoped LongMemEval export and lossless rendered-Markdown
    # matching. v7 adds narrow blank-placeholder equivalence and exact-span
    # non-memory authority. Successful v6 results remain reusable unless their
    # cached evidence contains that exact contradiction; empty successes are
    # unaffected. Repair-policy v7 adds safe recovery for provider-truncated
    # empty extractions, and v8 adds grounded splitting of otherwise unsupported
    # aggregates over explicitly structured assistant lists. Repair-policy v9
    # preserves those aggregates by reconstructing and verifying their exact
    # bounded source range. Repair-policy v10 deterministically classifies a
    # closed set of exact no-content source artifacts. Failed and partial
    # envelopes are regenerated because these policies can change their
    # recovery outcome. Evidence-matcher v4 envelopes remain invalid because
    # they may contain a now-rejected partial identifier. v3 did not create
    # pagination boundaries, so its successful envelopes remain safe.
    reusable_legacy_statuses = {
        ExtractionStatus.SUCCESS,
        ExtractionStatus.SUCCESS_EMPTY,
    }
    known_legacy_policy = policy_pair in {
        ("evidence_match_v3", "pass12_repair_v4"),
        ("evidence_match_v5", "pass12_repair_v5"),
        ("evidence_match_v5", "pass12_repair_v6"),
        ("evidence_match_v6", "pass12_repair_v7"),
        ("evidence_match_v6", "pass12_repair_v8"),
        ("evidence_match_v7", "pass12_repair_v8"),
        ("evidence_match_v7", "pass12_repair_v9"),
    }
    if not exact_policy and (
        not known_legacy_policy or status not in reusable_legacy_statuses
    ):
        return None
    if (
        not exact_policy
        and status is ExtractionStatus.SUCCESS
        and _cached_response_has_exact_evidence_conflict(data)
    ):
        # v7 gives grounded no-memory classifications authority over a concept
        # covering the exact same source span. Regenerate only legacy successes
        # that could change under that rule; all other successful and empty
        # envelopes remain reusable.
        return None
    diagnostics_data = metadata.get("diagnostics") or {}
    diagnostics_fields = {
        key: value
        for key, value in diagnostics_data.items()
        if key in ExtractionDiagnostics.__dataclass_fields__
        and key not in {"assessments", "non_memory_assessments"}
    }
    serialized_non_memory = diagnostics_data.get("non_memory_assessments", [])
    restored_non_memory: list[NonMemoryTagAssessment] = []
    if isinstance(serialized_non_memory, list):
        for item in serialized_non_memory:
            if not isinstance(item, dict):
                continue
            status_value = item.get("evidence_status")
            evidence_match = None
            if isinstance(status_value, str):
                try:
                    evidence_match = EvidenceMatch(
                        status=EvidenceStatus(status_value),
                        canonical_evidence=str(item.get("canonical_evidence", "")),
                        normalizations=tuple(
                            value
                            for value in item.get("normalizations", [])
                            if isinstance(value, str)
                        ),
                    )
                except ValueError:
                    evidence_match = None
            restored_non_memory.append(NonMemoryTagAssessment(
                raw_index=int(item.get("raw_index", 0)),
                raw=None,
                extraction_attempt=int(item.get("extraction_attempt", 1)),
                tag=item.get("tag") if isinstance(item.get("tag"), str) else None,
                evidence=(
                    item.get("evidence")
                    if isinstance(item.get("evidence"), str)
                    else None
                ),
                evidence_match=evidence_match,
                reason=(
                    item.get("reason")
                    if isinstance(item.get("reason"), str)
                    else None
                ),
            ))
    diagnostics_fields["non_memory_assessments"] = restored_non_memory
    diagnostics = ExtractionDiagnostics(**diagnostics_fields)
    if status is ExtractionStatus.PERMANENT_FAILURE:
        raise ExtractionFailure(
            stage=pass_identity,
            reason=metadata.get("reason", "cached_permanent_failure"),
            attempts=int(metadata.get("attempts", 0)),
            counts=diagnostics.as_cache_dict(),
            cached=True,
        )
    concepts = data.get("concepts")
    if not isinstance(concepts, list):
        return None
    non_memory_tags = data.get("non_memory_tags")
    if not isinstance(non_memory_tags, list):
        return None
    return ExtractionResult(
        status=status,
        candidates=concepts,
        diagnostics=diagnostics,
        non_memory_tags=non_memory_tags,
        cached=True,
    )


def run_grounded_extraction(
    runner,
    *,
    pass_identity: str,
    prompt: str,
    current_source: str,
    previous_context: str = "",
    wrong_speaker_source: str = "",
    source_format: str = PLAIN_SOURCE_FORMAT,
    allowed_types=None,
    max_concepts: int | None = None,
    max_tokens: int = 4096,
    context_log: str = "",
    log_fn: Callable[[str], None] = print,
) -> ExtractionResult:
    """Execute the settled Pass 1/2 validation and recovery policy."""

    from src.llm.errors import LLMTransientError

    source_hash = hashlib.sha256(
        current_source.encode("utf-8")
    ).hexdigest()
    cache_stage = (
        f"concepts:{pass_identity}:{EXTRACTION_POLICY_VERSION}:"
        f"{EXTRACTION_SCHEMA_VERSION}:max_tokens={max_tokens}:temperature=0"
    )
    attempt_budget = max(1, runner.validation_attempts)
    all_assessments: list[CandidateAssessment] = []
    preserved: list[CandidateAssessment] = []
    full_retry_count = 0
    non_memory_tags: list[dict[str, str]] = []
    non_memory_assessments: list[NonMemoryTagAssessment] = []
    recovery_outcome: str | None = None
    last_assessment: ResponseAssessment | None = None
    cached = False
    classification_repairs_attempted: set[str] = set()
    evidence_not_found_repair_attempted = False
    aggregate_range_repair_attempted = False
    diagnostic_events: list[dict[str, Any]] = []
    last_structural_error: StructuralResponseError | None = None
    failure_recovery: dict | None = None

    def completed_recovery_state(*, failed: bool) -> dict | None:
        if failure_recovery is None:
            if not failed or getattr(runner, "retry_extraction_failures", False) is not True:
                return None
            state = {
                "policy_version": FAILURE_RECOVERY_POLICY_VERSION,
                "completed_fresh_rounds": 0,
                "pending_round": False,
                "previous_failures": [],
            }
        else:
            state = copy.deepcopy(failure_recovery)
            state["completed_fresh_rounds"] += int(state["pending_round"])
            state["pending_round"] = False
        state["retry_at"] = (
            runner.clock_fn() + runner.extraction_recovery_cooldown_seconds
            if failed else 0.0
        )
        return state

    def preserve_non_memory_tags(items: Iterable[dict[str, str]]) -> None:
        seen = {
            (item["tag"], item["evidence"].casefold())
            for item in non_memory_tags
        }
        for item in items:
            identity = (item["tag"], item["evidence"].casefold())
            if identity not in seen:
                non_memory_tags.append(item)
                seen.add(identity)

    def finish(status: ExtractionStatus) -> ExtractionResult:
        nonlocal recovery_outcome, preserved
        preserved, superseded = _apply_exact_span_non_memory_authority(
            preserved,
            non_memory_assessments,
        )
        if superseded:
            diagnostic_events.append({
                "kind": "exact_span_non_memory_authority",
                "candidate_ids": [
                    item.temporary_id for item in superseded
                ],
            })
            recovery_outcome = "exact_span_non_memory_authority"
        winners = deduplicate_validated(preserved)

        repair_specs = (
            (
                "type",
                "type_issue",
                set(allowed_types or ALL_CONCEPT_TYPES),
            ),
            (
                "category",
                "category_issue",
                set(ALLOWED_CATEGORIES),
            ),
        )
        for field, issue_attribute, allowed_values in repair_specs:
            affected_candidates = [
                item for item in winners
                if getattr(item, issue_attribute) is not None
            ]
            if not affected_candidates or field in classification_repairs_attempted:
                continue

            classification_repairs_attempted.add(field)
            requested_ids = {item.temporary_id for item in affected_candidates}
            plural = "categories" if field == "category" else f"{field}s"
            try:
                classification_result = runner.run(
                    stage="concepts",
                    prompt=_classification_repair_prompt(
                        affected_candidates,
                        field=field,
                        allowed_values=allowed_values,
                    ),
                    expected_keys=plural,
                    validator=_classification_repair_validator(
                        requested_ids,
                        field=field,
                        allowed_values=allowed_values,
                    ),
                    initial_temperature=0.0,
                    max_tokens=512,
                    use_cache=False,
                    context_log=context_log,
                    request_label=f"{pass_identity}_{field}_repair",
                    validation_attempts_override=1,
                    record_structural_failure=False,
                )
                repaired_values = {
                    str(entry["repair_id"]): entry[field]
                    for entry in classification_result.parsed[plural]
                }
                for item in affected_candidates:
                    val = repaired_values[item.temporary_id]
                    item.candidate[field] = val
                    setattr(item, issue_attribute, None)
                    item.repair_quality = RepairQuality.LLM_REPAIR
                    item.disposition = CandidateDisposition.SAFE_REPAIRED
                    item.reason = f"{field}_llm_repaired"
                diagnostic_events.append({
                    "kind": f"{field}_repair",
                    "raw_response": classification_result.text,
                })
            except (StructuralResponseError, LLMTransientError) as exc:
                recovery_outcome = f"{field}_repair_failed"
                unresolved_ids = {item.temporary_id for item in affected_candidates}
                preserved = [
                    item for item in preserved
                    if item.temporary_id not in unresolved_ids
                ]
                winners = [
                    item for item in winners
                    if item.temporary_id not in unresolved_ids
                ]
                if winners:
                    status = ExtractionStatus.PARTIAL_SUCCESS
                else:
                    if isinstance(exc, LLMTransientError):
                        # Classification repair requests share the runner's
                        # generic ``concepts`` stage.  Preserve the owning
                        # Pass 1/Pass 2 identity when this failure must be
                        # deferred at the case level.
                        if not hasattr(exc, "ingestion_stage"):
                            setattr(exc, "ingestion_stage", pass_identity)
                        raise
                    return ExtractionResult(
                        status=ExtractionStatus.PERMANENT_FAILURE,
                        candidates=(),
                        diagnostics=_diagnostics_for(
                            all_assessments,
                            full_retry_count=full_retry_count,
                            non_memory_tags=non_memory_tags,
                            non_memory_assessments=non_memory_assessments,
                            recovery_outcome=recovery_outcome,
                        ),
                        non_memory_tags=non_memory_tags,
                    )

        if max_concepts is not None:
            winners = winners[:max_concepts]
        if not winners and non_memory_tags:
            status = ExtractionStatus.SUCCESS_EMPTY
        candidates = [dict(item.candidate) for item in winners]
        diagnostics = _diagnostics_for(
            all_assessments,
            full_retry_count=full_retry_count,
            non_memory_tags=non_memory_tags,
            non_memory_assessments=non_memory_assessments,
            recovery_outcome=recovery_outcome,
        )
        noteworthy = (
            status is ExtractionStatus.PARTIAL_SUCCESS
            or full_retry_count > 0
            or diagnostics.llm_repair_count > 0
            or diagnostics.hard_invalid_count > 0
            or recovery_outcome is not None
        )
        if noteworthy:
            _record_diagnostic(
                runner,
                pass_identity=pass_identity,
                attempt=max(1, full_retry_count + 1),
                kind="recovery",
                payload={
                    "events": diagnostic_events,
                    "status": status.value,
                    "candidates": candidates,
                    "diagnostics": diagnostics.as_cache_dict(),
                },
            )
        envelope = _cache_envelope(
            status=status,
            source_hash=source_hash,
            candidates=candidates,
            non_memory_tags=non_memory_tags,
            diagnostics=diagnostics,
            failure_recovery=completed_recovery_state(failed=False),
        )
        _write_final_cache(
            runner,
            prompt=prompt,
            cache_stage=cache_stage,
            envelope=envelope,
        )
        return ExtractionResult(
            status=status,
            candidates=candidates,
            diagnostics=diagnostics,
            non_memory_tags=non_memory_tags,
            cached=cached,
        )

    def fail_permanently(reason: str, attempts: int) -> ExtractionResult:
        nonlocal recovery_outcome
        if getattr(
            runner,
            "fallback_exhausted_extraction_to_empty",
            False,
        ):
            recovery_outcome = f"{reason}_exhausted_to_empty"
            diagnostic_events.append({
                "kind": "exhausted_extraction_to_empty",
                "attempt": max(1, attempts),
                "reason": reason,
                "preserved_verbatim_note": True,
            })
            log_fn(
                f"  [{context_log}] [EXTRACTION EMPTY FALLBACK] "
                f"pass={pass_identity} attempts={attempts} reason={reason}"
            )
            return finish(ExtractionStatus.SUCCESS_EMPTY)

        diagnostics = _diagnostics_for(
            all_assessments,
            full_retry_count=full_retry_count,
            non_memory_tags=non_memory_tags,
            non_memory_assessments=non_memory_assessments,
            recovery_outcome=reason,
        )
        _record_diagnostic(
            runner,
            pass_identity=pass_identity,
            attempt=max(1, attempts),
            kind="permanent_failure",
            payload={
                "events": diagnostic_events,
                "status": ExtractionStatus.PERMANENT_FAILURE.value,
                "reason": reason,
                "diagnostics": diagnostics.as_cache_dict(),
            },
        )
        recovery = completed_recovery_state(failed=True)
        envelope = _cache_envelope(
            status=ExtractionStatus.PERMANENT_FAILURE,
            source_hash=source_hash,
            candidates=[],
            non_memory_tags=non_memory_tags,
            diagnostics=diagnostics,
            reason=reason,
            attempts=attempts,
            failure_recovery=recovery,
        )
        _write_final_cache(
            runner,
            prompt=prompt,
            cache_stage=cache_stage,
            envelope=envelope,
        )
        raise ExtractionFailure(
            stage=pass_identity,
            reason=reason,
            attempts=attempts,
            counts=diagnostics.as_cache_dict(),
            retry_after_seconds=(
                runner.extraction_recovery_cooldown_seconds if recovery is not None else 0.0
            ),
            fresh_recovery_rounds=(recovery["completed_fresh_rounds"] if recovery is not None else 0),
            recovery_exhausted=(
                recovery is not None
                and recovery["completed_fresh_rounds"] >= runner.extraction_recovery_rounds
            ),
        )

    known_empty_artifact = _known_empty_source_artifact(
        current_source,
        source_format=source_format,
    )
    if known_empty_artifact is not None:
        non_memory_tag, non_memory_assessment, artifact_kind = (
            known_empty_artifact
        )
        preserve_non_memory_tags([non_memory_tag])
        non_memory_assessments.append(non_memory_assessment)
        recovery_outcome = "known_empty_source_artifact"
        diagnostic_events.append({
            "kind": "known_empty_source_artifact",
            "artifact_kind": artifact_kind,
            "tag": non_memory_tag["tag"],
            "evidence": non_memory_tag["evidence"],
            "llm_called": False,
        })
        log_fn(
            f"  [{context_log}] [KNOWN EMPTY SOURCE] "
            f"pass={pass_identity} kind={artifact_kind}"
        )
        return finish(ExtractionStatus.SUCCESS_EMPTY)

    for attempt in range(1, attempt_budget + 1):
        attempt_prompt = (
            prompt
            if attempt == 1
            else _full_retry_prompt(
                prompt,
                assessment=last_assessment,
                non_memory_assessments=non_memory_assessments,
                structural_error=last_structural_error,
            )
        )
        run_kwargs = {
            "stage": "concepts",
            "cache_stage": cache_stage,
            "prompt": attempt_prompt,
            "expected_keys": "concepts",
            "validator": _concepts_response_validator(current_source),
            "initial_temperature": min(1.0, 0.3 * (attempt - 1)),
            "max_tokens": min(max_tokens * (2 ** (attempt - 1)), 16384),
            "context_log": context_log,
            "request_label": (
                pass_identity
                if attempt == 1
                else f"{pass_identity}_full_retry_{attempt}"
            ),
            "validation_attempts_override": 1,
            "record_structural_failure": False,
        }
        try:
            stage_result = runner.run(
                use_cache=attempt == 1,
                **run_kwargs,
            )
            cached = stage_result.cached
            if cached:
                try:
                    cached_result = _result_from_cached_envelope(
                        stage_result.parsed,
                        pass_identity=pass_identity,
                        source_hash=source_hash,
                    )
                except ExtractionFailure as failure:
                    if getattr(runner, "retry_extraction_failures", False) is not True:
                        raise
                    failure_recovery = _prepare_failed_extraction_refresh(
                        runner, data=stage_result.parsed, failure=failure,
                        prompt=prompt, cache_stage=cache_stage,
                        pass_identity=pass_identity,
                    )
                    cached_result = None
                if cached_result is not None:
                    return cached_result

                # A raw or differently versioned cache entry is not a hit for
                # this policy, even in legacy caches whose filename omits stage.
                if failure_recovery is None:
                    _safe_call_cache(
                        runner.cache.delete,
                        prompt,
                        stage=cache_stage,
                    )
                stage_result = runner.run(use_cache=False, **run_kwargs)
                cached = False
        except StructuralResponseError as error:
            last_structural_error = error
            recovery_outcome = "structural_output_failure"
            diagnostic_events.append({
                "kind": "stage_structural_failure",
                "attempt": attempt,
                "error": str(error),
                "raw_response": getattr(error, "raw_response", None),
                "parsed_snapshot": getattr(error, "parsed_snapshot", None),
                "artifact_path": getattr(error, "artifact_path", None),
            })
            salvaged = None
            if getattr(error, "output_token_limit_reached", False):
                salvaged = _salvage_truncated_empty_extraction(
                    getattr(error, "raw_response", ""),
                    current_source=current_source,
                    attempt=attempt,
                    source_format=source_format,
                )
            if salvaged is not None:
                salvaged_tags, salvaged_assessments = salvaged
                preserve_non_memory_tags(salvaged_tags)
                non_memory_assessments.extend(salvaged_assessments)
                recovery_outcome = "salvaged_truncated_empty_extraction"
                diagnostic_events.append({
                    "kind": "truncated_empty_extraction_salvage",
                    "attempt": attempt,
                    "completed_label_count": len(salvaged_assessments),
                    "grounded_label_count": len(salvaged_tags),
                })
                return finish(ExtractionStatus.SUCCESS_EMPTY)
            if attempt < attempt_budget:
                full_retry_count += 1
                continue
            if preserved:
                return finish(ExtractionStatus.PARTIAL_SUCCESS)
            if non_memory_tags:
                recovery_outcome = "structural_failure_after_grounded_classification"
                return finish(ExtractionStatus.SUCCESS_EMPTY)
            return fail_permanently("received_unusable_output", attempt)
        except LLMTransientError as error:
            # StageRunner reports its shared request stage as ``concepts``.
            # Preserve the owning Pass 1/Pass 2 identity for deferred-retry
            # diagnostics without changing provider retry behavior.
            if not hasattr(error, "ingestion_stage"):
                setattr(error, "ingestion_stage", pass_identity)
            if preserved:
                recovery_outcome = "provider_failure_during_recovery"
                return finish(ExtractionStatus.PARTIAL_SUCCESS)
            if non_memory_tags:
                recovery_outcome = "provider_failure_after_grounded_classification"
                return finish(ExtractionStatus.SUCCESS_EMPTY)
            raise

        last_structural_error = None
        raw_entries = normalize_concepts_container(stage_result.parsed)
        current_non_memory_tags, current_non_memory_assessments = assess_non_memory_tags(
            stage_result.parsed,
            current_source=current_source,
            attempt=attempt,
            source_format=source_format,
        )
        preserve_non_memory_tags(current_non_memory_tags)
        non_memory_assessments.extend(current_non_memory_assessments)
        assessment = assess_response(
            raw_entries,
            attempt=attempt,
            current_source=current_source,
            previous_context=previous_context,
            wrong_speaker_source=wrong_speaker_source,
            allowed_types=allowed_types,
            source_format=source_format,
        )
        last_assessment = assessment
        all_assessments.extend(assessment.candidates)
        preserved.extend(assessment.valid)
        rejected_non_memory = [
            item for item in current_non_memory_assessments if not item.valid
        ]
        if rejected_non_memory:
            diagnostic_events.append({
                "kind": "non_memory_label_rejection",
                "attempt": attempt,
                "labels": [
                    {
                        "raw_index": item.raw_index,
                        "tag": item.tag,
                        "evidence": item.evidence,
                        "reason": item.reason,
                        "evidence_status": (
                            item.evidence_match.status.value
                            if item.evidence_match else None
                        ),
                    }
                    for item in rejected_non_memory
                ],
            })
        if assessment.repairable or assessment.hard_invalid:
            diagnostic_events.append({
                "kind": "extraction_response",
                "attempt": attempt,
                **_assessment_diagnostic(
                    assessment,
                    response=stage_result.text,
                ),
            })
        log_fn(
            f"  [{context_log}] [EXTRACTION VALIDATION] "
            f"pass={pass_identity} attempt={attempt}/{attempt_budget} "
            f"valid={len(assessment.valid)} "
            f"repairable={len(assessment.repairable)} "
            f"hard_invalid={len(assessment.hard_invalid)} "
            f"raw_duplicates={sum(item.disposition is CandidateDisposition.RAW_DUPLICATE for item in assessment.candidates)}"
        )

        if assessment.explicit_empty:
            if preserved:
                recovery_outcome = "full_retry_returned_empty"
                return finish(ExtractionStatus.PARTIAL_SUCCESS)
            if non_memory_tags:
                return finish(ExtractionStatus.SUCCESS_EMPTY)
            recovery_outcome = "ungrounded_empty_classification"
            if attempt < attempt_budget:
                full_retry_count += 1
                continue
            return fail_permanently("received_unusable_output", attempt)

        repairable: list[CandidateAssessment] = []
        if assessment.repairable:
            for item in assessment.repairable:
                if item.reason != "evidence_not_found":
                    repairable.append(item)
                    continue
                if evidence_not_found_repair_attempted:
                    item.disposition = CandidateDisposition.HARD_INVALID
                    item.reason = "evidence_repair_budget_exhausted"
                    continue
                repairable.append(item)
            if any(
                item.reason == "evidence_not_found"
                for item in repairable
            ):
                evidence_not_found_repair_attempted = True

        if repairable and not aggregate_range_repair_attempted:
            aggregate_candidates: list[CandidateAssessment] = []
            aggregate_reconstructions: dict[str, AggregateRangeReconstruction] = {}
            for item in repairable:
                if item.reason != "noncontiguous_evidence":
                    continue
                reconstruction = _reconstruct_aggregate_range(
                    item,
                    current_source=current_source,
                )
                if reconstruction is not None:
                    aggregate_candidates.append(item)
                    aggregate_reconstructions[item.temporary_id] = reconstruction

            if aggregate_candidates:
                aggregate_range_repair_attempted = True
                requested_ids = {
                    item.temporary_id for item in aggregate_candidates
                }
                try:
                    support_result = runner.run(
                        stage="concepts",
                        prompt=_aggregate_support_prompt(
                            aggregate_candidates,
                            aggregate_reconstructions,
                        ),
                        expected_keys="supports",
                        validator=_aggregate_support_validator(requested_ids),
                        initial_temperature=0.0,
                        max_tokens=1024,
                        use_cache=False,
                        context_log=context_log,
                        request_label=f"{pass_identity}_aggregate_range_support",
                        validation_attempts_override=1,
                        record_structural_failure=False,
                    )
                    aggregate_recovered = _apply_aggregate_supports(
                        aggregate_candidates,
                        aggregate_reconstructions,
                        support_result.parsed["supports"],
                        current_source=current_source,
                        previous_context=previous_context,
                        wrong_speaker_source=wrong_speaker_source,
                        allowed_types=allowed_types,
                        source_format=source_format,
                    )
                    preserved.extend(aggregate_recovered)
                    recovered_ids = {
                        item.temporary_id for item in aggregate_recovered
                    }
                    diagnostic_events.append({
                        "kind": "aggregate_range_reconstruction",
                        "attempt": attempt,
                        "raw_response": support_result.text,
                        "candidates": [
                            {
                                "repair_id": item.temporary_id,
                                "original_evidence": aggregate_reconstructions[
                                    item.temporary_id
                                ].original_evidence,
                                "canonical_evidence": aggregate_reconstructions[
                                    item.temporary_id
                                ].canonical_evidence,
                                "fragment_spans": [
                                    list(span)
                                    for span in aggregate_reconstructions[
                                        item.temporary_id
                                    ].fragment_spans
                                ],
                                "block_kind": aggregate_reconstructions[
                                    item.temporary_id
                                ].block_kind,
                                "support_status": next(
                                    support["status"]
                                    for support in support_result.parsed["supports"]
                                    if support["repair_id"] == item.temporary_id
                                ),
                                "accepted": item.temporary_id in recovered_ids,
                            }
                            for item in aggregate_candidates
                        ],
                    })
                    repairable = [
                        item for item in repairable
                        if item.temporary_id not in recovered_ids
                    ]
                except (StructuralResponseError, LLMTransientError) as error:
                    recovery_outcome = "aggregate_range_support_failed"
                    diagnostic_events.append({
                        "kind": "aggregate_range_reconstruction_failure",
                        "attempt": attempt,
                        "requested_ids": sorted(requested_ids),
                        "error": str(error),
                    })

        if repairable:
            requested = {
                item.temporary_id: (
                    "content" if item.reason == "ambiguous_content" else "evidence"
                )
                for item in repairable
            }
            recovered: list[CandidateAssessment] = []
            try:
                repair_result = runner.run(
                    stage="concepts",
                    prompt=_repair_prompt(
                        current_source=current_source,
                        candidates=repairable,
                    ),
                    expected_keys="repairs",
                    validator=_repair_validator(requested),
                    initial_temperature=0.0,
                    max_tokens=1024,
                    use_cache=False,
                    context_log=context_log,
                    request_label=f"{pass_identity}_candidate_repair",
                    validation_attempts_override=1,
                    record_structural_failure=False,
                )
                recovered = _apply_repairs(
                    repairable,
                    repair_result.parsed["repairs"],
                    current_source=current_source,
                    previous_context=previous_context,
                    wrong_speaker_source=wrong_speaker_source,
                    allowed_types=allowed_types,
                    source_format=source_format,
                )
                preserved.extend(recovered)
                diagnostic_events.append({
                    "kind": "candidate_repair",
                    "attempt": attempt,
                    "requested_ids": sorted(requested),
                    "raw_response": repair_result.text,
                    "recovered_ids": [
                        item.temporary_id for item in recovered
                    ],
                })
            except (StructuralResponseError, LLMTransientError):
                recovery_outcome = "candidate_repair_failed"

            recovered_ids = {
                item.temporary_id for item in recovered
            }
            if (
                len(recovered_ids) == len(repairable)
                and recovery_outcome == "aggregate_range_support_failed"
            ):
                recovery_outcome = None
            elif len(recovered_ids) != len(repairable):
                if recovery_outcome not in {
                    "candidate_repair_failed",
                    "aggregate_range_support_failed",
                }:
                    recovery_outcome = "repair_returned_unsupported"

        if assessment.needs_full_retry:
            if attempt < attempt_budget:
                full_retry_count += 1
                continue
            if preserved:
                recovery_outcome = "full_retry_budget_exhausted"
                return finish(ExtractionStatus.PARTIAL_SUCCESS)
            if non_memory_tags:
                recovery_outcome = "grounded_non_memory_classification_preserved"
                return finish(ExtractionStatus.SUCCESS_EMPTY)
            return fail_permanently(
                "zero_usable_candidates_after_validation",
                attempt,
            )



        unresolved = any(
            item.disposition is CandidateDisposition.HARD_INVALID
            for item in all_assessments
        ) or recovery_outcome is not None or bool(rejected_non_memory)
        return finish(
            ExtractionStatus.PARTIAL_SUCCESS
            if unresolved
            else ExtractionStatus.SUCCESS
        )

    return fail_permanently(
        "extraction_attempt_budget_exhausted",
        attempt_budget,
    )
