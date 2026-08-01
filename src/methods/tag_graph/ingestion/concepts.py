from typing import Callable, List
from dataclasses import dataclass

from src.methods.tag_graph.ingestion.prompts import (
    format_user_concept_prompt,
    format_assistant_concept_prompt,
)
from src.methods.tag_graph.ingestion.validation import (
    validate_concept_response_generator,
    check_evidence_in_source,
    extract_json_with_key,
)
from src.methods.tag_graph.ingestion.stage_runner import IngestionStageRunner


ASSISTANT_CONCEPT_LIMIT = 12
ASSISTANT_CONCEPT_MAX_TOKENS = 1536


@dataclass(frozen=True)
class ConceptStageResult:
    concepts: List[dict]
    cached: bool


def add_candidate_ids(concepts: List[dict], prefix: str) -> List[dict]:
    """Assign unique sequential alphanumeric IDs (e.g. u1, u2) programmatically."""
    return [{"id": f"{prefix}{index}", **concept} for index, concept in enumerate(concepts, start=1)]


def validate_concepts(
    concepts: List[dict],
    source_text: str,
    context_log: str = "",
    log_fn: Callable[[str], None] = print,
    max_concepts: int | None = None,
) -> List[dict]:
    valid = []

    total_generated = len(concepts)
    rejected_evidence = 0
    prefix = f"[{context_log}] " if context_log else ""

    for concept in concepts:
        if not isinstance(concept, dict):
            continue
        content = str(concept.get("content", "")).strip()
        evidence = str(concept.get("evidence", "")).strip()
        concept_type = str(concept.get("type", "")).strip()

        if not content or not evidence or not concept_type:
            continue

        if not check_evidence_in_source(evidence, source_text):
            rejected_evidence += 1
            log_fn(f"  {prefix}[EVIDENCE REJECTED] Content: {content!r} | Evidence: {evidence!r}")
            continue

        valid.append({
            "type": concept_type,
            "content": content,
            "evidence": evidence,
        })

    if max_concepts is not None and len(valid) > max_concepts:
        log_fn(
            f"  {prefix}[CONCEPT LIMIT] Retaining first "
            f"{max_concepts} of {len(valid)} grounded concepts."
        )
        valid = valid[:max_concepts]

    accepted = len(valid)
    if rejected_evidence > 0 or (total_generated > 0 and accepted == 0):
        log_fn(
            f"  {prefix}[CONCEPTS STATS] Generated: {total_generated} | Accepted: {accepted} | Rejected (Evidence Mismatch): {rejected_evidence}")

    return valid


def extract_user_concepts(runner: IngestionStageRunner, *, user_text: str, history_context: str, cache_dir=None,
                          context_log: str = "", log_fn: Callable[[str], None] = print, ) -> ConceptStageResult:
    """Pass 1: Extract, validate, and ID user concepts."""
    prompt = format_user_concept_prompt(user_text, history_context)

    result = runner.run(
        stage="concepts",
        prompt=prompt,
        expected_keys="concepts",
        validator=validate_concept_response_generator(user_text, history_context, context_log, log_fn),
        initial_temperature=0.0,
        max_tokens=4096,
        use_cache=True,
        context_log=context_log,
        request_label="pass_1_user_concepts",
        soft_final_validation=True,
    )

    data = extract_json_with_key(result.text, "concepts")
    concepts = data.get("concepts", []) if isinstance(data, dict) else []
    validated = validate_concepts(concepts, user_text, context_log, log_fn)
    concepts_with_ids = add_candidate_ids(validated, "u")
    return ConceptStageResult(concepts=concepts_with_ids, cached=result.cached)


def extract_assistant_concepts(runner: IngestionStageRunner, *, user_text: str, assistant_text: str, cache_dir=None,
                               context_log: str = "", log_fn: Callable[[str], None] = print, ) -> ConceptStageResult:
    """Pass 2: Extract, validate, and ID assistant concepts."""
    if not assistant_text:
        return ConceptStageResult(concepts=[], cached=True)

    prompt = format_assistant_concept_prompt(user_text, assistant_text)

    result = runner.run(
        stage="concepts",
        prompt=prompt,
        expected_keys="concepts",
        validator=validate_concept_response_generator(
            assistant_text,
            user_text,
            context_log,
            log_fn,
            max_concepts=ASSISTANT_CONCEPT_LIMIT,
        ),
        initial_temperature=0.0,
        max_tokens=ASSISTANT_CONCEPT_MAX_TOKENS,
        use_cache=True,
        context_log=context_log,
        request_label="pass_2_assistant_concepts",
        soft_final_validation=True,
    )

    data = extract_json_with_key(result.text, "concepts")
    concepts = data.get("concepts", []) if isinstance(data, dict) else []
    validated = validate_concepts(
        concepts,
        assistant_text,
        context_log,
        log_fn,
        max_concepts=ASSISTANT_CONCEPT_LIMIT,
    )
    concepts_with_ids = add_candidate_ids(validated, "a")
    return ConceptStageResult(concepts=concepts_with_ids, cached=result.cached)
