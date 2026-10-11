from typing import Callable, List
from dataclasses import dataclass, field

from src.methods.tag_graph.ingestion.prompts import (
    format_user_concept_prompt,
    format_assistant_concept_prompt,
)
from src.methods.tag_graph.ingestion.extraction import run_grounded_extraction
from src.methods.tag_graph.ingestion.validation import (
    ASSISTANT_CONCEPT_TYPES,
    USER_CONCEPT_TYPES,
)
from src.methods.tag_graph.ingestion.stage_runner import IngestionStageRunner
from src.methods.tag_graph.ingestion.extraction_contracts import (
    ExtractionDiagnostics,
    ExtractionStatus,
)


ASSISTANT_CONCEPT_MAX_TOKENS = 4096


@dataclass(frozen=True)
class ConceptStageResult:
    concepts: List[dict]
    cached: bool
    extraction_status: ExtractionStatus = ExtractionStatus.SUCCESS
    diagnostics: ExtractionDiagnostics = field(
        default_factory=ExtractionDiagnostics
    )
    non_memory_tags: List[dict] = field(default_factory=list)


def add_candidate_ids(concepts: List[dict], prefix: str) -> List[dict]:
    """Assign unique sequential alphanumeric IDs (e.g. u1, u2) programmatically."""
    return [{"id": f"{prefix}{index}", **concept} for index, concept in enumerate(concepts, start=1)]


def validate_concepts(
    concepts: List[dict],
    source_text: str,
    context_log: str = "",
    log_fn: Callable[[str], None] = print,
    max_concepts: int | None = None,
    allowed_types=None,
) -> List[dict]:
    """Compatibility helper using the contract classifier without LLM recovery."""
    from src.methods.tag_graph.ingestion.extraction import (
        assess_response,
        deduplicate_validated,
    )

    prefix = f"[{context_log}] " if context_log else ""
    assessment = assess_response(
        concepts,
        attempt=1,
        current_source=source_text,
        allowed_types=allowed_types,
    )
    for candidate in assessment.hard_invalid + assessment.repairable:
        log_fn(
            f"  {prefix}[EVIDENCE REJECTED] "
            f"{candidate.temporary_id}: {candidate.reason}"
        )
    valid = []
    for candidate in deduplicate_validated(assessment.valid):
        if candidate.type_issue is None and candidate.category_issue is None:
            valid.append(dict(candidate.candidate))


    if max_concepts is not None and len(valid) > max_concepts:
        log_fn(
            f"  {prefix}[CONCEPT LIMIT] Retaining first "
            f"{max_concepts} of {len(valid)} grounded concepts."
        )
        valid = valid[:max_concepts]

    if assessment.unusable_count:
        log_fn(
            f"  {prefix}[CONCEPTS STATS] Generated: {len(concepts)} | "
            f"Accepted: {len(valid)} | Unusable: {assessment.unusable_count}"
        )

    return valid


def extract_user_concepts(runner: IngestionStageRunner, *, user_text: str, history_context: str, cache_dir=None,
                          source_format: str = "plain", context_log: str = "",
                          log_fn: Callable[[str], None] = print, ) -> ConceptStageResult:
    """Pass 1: Extract, validate, and ID user concepts."""
    if not user_text:
        return ConceptStageResult(
            concepts=[],
            cached=True,
            extraction_status=ExtractionStatus.SUCCESS_EMPTY,
            diagnostics=ExtractionDiagnostics(),
        )
    prompt = format_user_concept_prompt(user_text, history_context)

    result = run_grounded_extraction(
        runner,
        pass_identity="pass_1_user_concepts",
        prompt=prompt,
        current_source=user_text,
        previous_context=history_context,
        source_format=source_format,
        allowed_types=USER_CONCEPT_TYPES,
        max_tokens=4096,
        context_log=context_log,
        log_fn=log_fn,
    )
    concepts_with_ids = add_candidate_ids(result.candidates, "u")
    return ConceptStageResult(
        concepts=concepts_with_ids,
        cached=result.cached,
        extraction_status=result.status,
        diagnostics=result.diagnostics,
        non_memory_tags=result.non_memory_tags,
    )


def extract_assistant_concepts(runner: IngestionStageRunner, *, user_text: str, assistant_text: str, cache_dir=None,
                               source_format: str = "plain", context_log: str = "",
                               log_fn: Callable[[str], None] = print, ) -> ConceptStageResult:
    """Pass 2: Extract, validate, and ID assistant concepts."""
    if not assistant_text:
        return ConceptStageResult(
            concepts=[],
            cached=True,
            extraction_status=ExtractionStatus.SUCCESS_EMPTY,
            diagnostics=ExtractionDiagnostics(),
        )

    prompt = format_assistant_concept_prompt(user_text, assistant_text)

    result = run_grounded_extraction(
        runner,
        pass_identity="pass_2_assistant_concepts",
        prompt=prompt,
        current_source=assistant_text,
        wrong_speaker_source=user_text,
        source_format=source_format,
        allowed_types=ASSISTANT_CONCEPT_TYPES,
        max_tokens=ASSISTANT_CONCEPT_MAX_TOKENS,
        context_log=context_log,
        log_fn=log_fn,
    )
    concepts_with_ids = add_candidate_ids(result.candidates, "a")
    return ConceptStageResult(
        concepts=concepts_with_ids,
        cached=result.cached,
        extraction_status=result.status,
        diagnostics=result.diagnostics,
        non_memory_tags=result.non_memory_tags,
    )
