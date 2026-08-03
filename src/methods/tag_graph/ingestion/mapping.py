from typing import Callable, List, Dict, Any
from dataclasses import dataclass

from src.methods.tag_graph.ingestion.prompts import format_concept_mapping_prompt
from src.methods.tag_graph.ingestion.validation import (
    validate_mapping_response_generator,
    normalize_category_name,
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


def _mapping_batches(candidates: List[dict]) -> List[List[dict]]:
    return [
        candidates[start:start + MAPPING_BATCH_SIZE]
        for start in range(0, len(candidates), MAPPING_BATCH_SIZE)
    ]


def _empty_mapping_metrics() -> Dict[str, Any]:
    return {
        "proposed": 0,
        "retained": 0,
        "discarded": 0,
        "expected_candidates": 0,
        "lost_candidates": 0,
        "lost_candidate_ids": [],
    }


def _add_mapping_metrics(
    aggregate: Dict[str, Any],
    batch_metrics: Dict[str, Any],
) -> None:
    for key in (
        "proposed",
        "retained",
        "discarded",
        "expected_candidates",
        "lost_candidates",
    ):
        aggregate[key] += batch_metrics.get(key, 0)
    aggregate["lost_candidate_ids"].extend(
        batch_metrics.get("lost_candidate_ids", [])
    )


def map_concepts(runner: IngestionStageRunner, *, candidates: List[dict], current_tags: List[str], user_text: str,
                 assistant_text: str, context_log: str = "", log_fn: Callable[[str], None] = print) -> MappingStageResult:
    """Pass 3: Map candidate concepts in bounded, independently cached batches."""
    if not candidates:
        return MappingStageResult(mappings=[], cached=True, metrics={})

    mappings = []
    metrics = _empty_mapping_metrics()
    all_cached = True
    batches = _mapping_batches(candidates)

    if len(batches) > 1:
        log_fn(
            f"  [PASS 3] Mapping {len(candidates)} candidates in "
            f"{len(batches)} batches of up to {MAPPING_BATCH_SIZE}."
        )

    for batch_index, batch in enumerate(batches, start=1):
        prompt = format_concept_mapping_prompt(
            batch,
            current_tags,
            user_text,
            assistant_text,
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
                mapping["category"] = normalize_category_name(
                    mapping["category"]
                )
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
            category = str(cand.get("category", "extra")).strip().lower()
            inferred_preference = m.get("is_preference") is True
            candidate_type = (
                "preference"
                if inferred_preference
                else cand.get("type", "")
            )
            proposed_mapping = {
                "candidate_id": candidate_id,
                "candidate_content": cand.get("content", ""),
                "candidate_type": candidate_type,
                "category": category,
                "tag": tag
            }
            if inferred_preference:
                proposed_mapping["is_preference"] = True
            proposed_mappings.append(proposed_mapping)
    return proposed_mappings
