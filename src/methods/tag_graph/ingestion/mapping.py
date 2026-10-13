from typing import Callable, List, Dict, Any
from dataclasses import dataclass

from src.methods.tag_graph.ingestion.errors import (
    IngestionInvariantError,
    StructuralResponseError,
)
from src.methods.tag_graph.ingestion.prompts import (
    format_concept_mapping_prompt,
    format_mapping_repair_prompt,
    select_mapping_ontology,
    MAPPING_ONTOLOGY_CANDIDATE_LIMIT,
)
from src.methods.tag_graph.ingestion.validation import (
    validate_mapping_response_generator,
    normalize_category_strict,
    extract_json_with_key,
)
from src.methods.tag_graph.ingestion.stage_runner import IngestionStageRunner


MAPPING_BATCH_SIZE = 8
MAPPING_BATCH_MAX_TOKENS = 1024


@dataclass(frozen=True)
class MappingStageResult:
    mappings: List[dict]
    cached: bool
    metrics: Dict[str, Any]


def _add_mapping_metrics(target: Dict[str, Any], batch: Dict[str, Any]) -> None:
    target["proposed"] = target.get("proposed", 0) + batch.get("proposed", 0)
    target["retained"] = target.get("retained", 0) + batch.get("retained", 0)
    target["discarded"] = target.get("discarded", 0) + batch.get("discarded", 0)
    target["expected_candidates"] = target.get(
        "expected_candidates", 0
    ) + batch.get("expected_candidates", 0)
    target["lost_candidates"] = target.get(
        "lost_candidates", 0
    ) + batch.get("lost_candidates", 0)
    target.setdefault("lost_candidate_ids", []).extend(
        batch.get("lost_candidate_ids", [])
    )
    if "canonical_root_rewrites" in batch:
        target["canonical_root_rewrites"] = (
            target.get("canonical_root_rewrites", 0)
            + batch.get("canonical_root_rewrites", 0)
        )
    if "recovered_reserved_preference_prefixes" in batch:
        target["recovered_reserved_preference_prefixes"] = (
            target.get("recovered_reserved_preference_prefixes", 0)
            + batch.get("recovered_reserved_preference_prefixes", 0)
        )
    if "clock_separator_normalizations" in batch:
        target["clock_separator_normalizations"] = (
            target.get("clock_separator_normalizations", 0)
            + batch.get("clock_separator_normalizations", 0)
        )


def map_concepts(

    runner: IngestionStageRunner,
    *,
    candidates: List[dict],
    current_tags: List[str],
    user_text: str,
    assistant_text: str,
    context_log: str = "",
    log_fn: Callable[[str], None] = print,
) -> MappingStageResult:
    """Pass 3: Map candidate concepts to ontology tags in deterministic batches."""
    if not candidates:
        return MappingStageResult(mappings=[], cached=True, metrics={})

    batches = [
        candidates[i : i + MAPPING_BATCH_SIZE]
        for i in range(0, len(candidates), MAPPING_BATCH_SIZE)
    ]

    mappings = []
    all_cached = True
    metrics: Dict[str, Any] = {}

    for batch_index, batch in enumerate(batches, start=1):
        batch_concept_text = " ".join(
            str(cand.get("content", "")).strip()
            for cand in batch
            if str(cand.get("content", "")).strip()
        )
        rel_parts = [t for t in (user_text.strip(), assistant_text.strip(), batch_concept_text) if t]
        batch_relevance_text = " ".join(rel_parts)

        selection = select_mapping_ontology(
            batch_relevance_text,
            current_tags,
            limit=MAPPING_ONTOLOGY_CANDIDATE_LIMIT,
        )

        prompt = format_concept_mapping_prompt(
            batch,
            selection=selection,
        )


        result = runner.run(
            stage="mappings",
            prompt=prompt,
            expected_keys="mappings",
            validator=validate_mapping_response_generator(batch),
            initial_temperature=0.0,
            max_tokens=MAPPING_BATCH_MAX_TOKENS,
            use_cache=True,
            context_log=context_log,
            request_label=(
                f"pass_3_mapping_batch_{batch_index}_of_{len(batches)}"
            ),
            soft_final_validation=False,
            repair_prompt_builder=lambda base_prompt, error: format_mapping_repair_prompt(
                base_prompt=base_prompt,
                error=error,
                candidates=batch,
            ),
        )
        all_cached = all_cached and result.cached

        data = extract_json_with_key(result.text, "mappings")
        batch_mappings = (
            data.get("mappings", [])
            if isinstance(data, dict)
            else []
        )
        for mapping in batch_mappings:
            if isinstance(mapping, dict) and "category" in mapping:
                cat = normalize_category_strict(mapping["category"])
                if cat is None:
                    raise StructuralResponseError(
                        "Pass 3 emitted mapping with invalid category"
                    )
                mapping["category"] = cat
        mappings.extend(batch_mappings)

        batch_metrics = (
            data.get("_metrics") if isinstance(data, dict) else None
        )
        _add_mapping_metrics(metrics, batch_metrics or {})

    return MappingStageResult(
        mappings=mappings,
        cached=all_cached,
        metrics=metrics,
    )


def enrich_mappings(mappings: List[dict], candidates: List[dict]) -> List[dict]:
    """Format mapping records to pass to Pass 4."""
    proposed_mappings = []
    candidate_by_id = {c["id"]: c for c in candidates}
    for m in mappings:
        if not isinstance(m, dict):
            continue
        candidate_id = str(m.get("candidate_id", "")).strip()
        tag = str(m.get("tag", "")).strip()
        if candidate_id in candidate_by_id and tag:
            cand = candidate_by_id[candidate_id]
            category = normalize_category_strict(cand.get("category"))
            if category is None:
                raise IngestionInvariantError(
                    "Pass 3 received candidate with invalid category"
                )
            candidate_type = str(cand.get("type", ""))
            proposed_mapping = {
                "candidate_id": candidate_id,
                "candidate_content": cand.get("content", ""),
                "candidate_type": candidate_type,
                "category": category,
                "tag": tag,
            }
            proposed_mappings.append(proposed_mapping)
    return proposed_mappings
