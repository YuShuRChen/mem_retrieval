import json
from pathlib import Path
from typing import Callable, Tuple, List, Dict, Any
from dataclasses import dataclass

from src.methods.tag_graph.ingestion.prompts import format_concept_mapping_prompt
from src.methods.tag_graph.ingestion.validation import (
    validate_mapping_response_generator,
    normalize_category_name,
    extract_json_with_key,
)
from src.methods.tag_graph.ingestion.stage_runner import IngestionStageRunner

@dataclass(frozen=True)
class MappingStageResult:
    mappings: List[dict]
    cached: bool
    metrics: Dict[str, Any]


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
    """Pass 3: Map candidate concepts to categories and tags with keep/drop actions."""
    if not candidates:
        return MappingStageResult(mappings=[], cached=True, metrics={})

    prompt = format_concept_mapping_prompt(candidates, current_tags, user_text, assistant_text)
    
    result = runner.run(
        stage="mappings",
        prompt=prompt,
        expected_keys="mappings",
        validator=validate_mapping_response_generator(candidates),
        initial_temperature=0.0,
        max_tokens=8192,
        use_cache=True,
        context_log=context_log
    )

    data = extract_json_with_key(result.text, "mappings")
    mappings = data.get("mappings", []) if isinstance(data, dict) else []
    for mapping in mappings:
        if isinstance(mapping, dict) and "category" in mapping:
            mapping["category"] = normalize_category_name(mapping["category"])

    metrics = data.get("_metrics") if isinstance(data, dict) else {}
    if metrics is None:
        metrics = {}
    return MappingStageResult(mappings=mappings, cached=result.cached, metrics=metrics)


def enrich_mappings(
    mappings: List[dict],
    candidates: List[dict],
) -> List[dict]:
    """Format mapping records to pass to Pass 4."""
    proposed_mappings = []
    candidate_by_id = {c["id"]: c for c in candidates}
    for m in mappings:
        if not isinstance(m, dict):
            continue
        candidate_id = str(m.get("candidate_id", "")).strip()
        category = str(m.get("category", "")).strip().lower()
        tag = str(m.get("tag", "")).strip()
        if candidate_id in candidate_by_id and category and tag:
            cand = candidate_by_id[candidate_id]
            proposed_mappings.append({
                "candidate_id": candidate_id,
                "candidate_content": cand.get("content", ""),
                "candidate_type": cand.get("type", ""),
                "category": category,
                "tag": tag
            })
    return proposed_mappings
