from typing import Callable, Dict, List, Any
from dataclasses import dataclass

from src.methods.tag_graph.ingestion.prompts import format_pruning_prompt
from src.methods.tag_graph.ingestion.validation import (
    validate_pruning_response_generator,
    extract_json_with_key,
)
from src.methods.tag_graph.ingestion.stage_runner import IngestionStageRunner


def pruning_max_tokens(proposed_count: int) -> int:
    """Bound Pass 4 output by the number of mappings it may retain."""

    if proposed_count <= 8:
        return 1024
    if proposed_count <= 16:
        return 2048
    return 4096


@dataclass(frozen=True)
class PruningStageResult:
    mappings: List[dict]
    tags: Dict[str, List[str]]
    cached: bool
    metrics: Dict[str, Any]


def categorize_retained_mappings(
    mappings: List[dict],
) -> Dict[str, List[str]]:
    categories = ("who", "what", "when", "where", "why", "extra")
    tags = {category: [] for category in categories}
    seen = set()
    for mapping in mappings:
        if not isinstance(mapping, dict):
            continue
        categories_value = mapping.get("categories")
        if isinstance(categories_value, list):
            mapping_categories = categories_value
        else:
            mapping_categories = [mapping.get("category")]
        tag = mapping.get("tag")
        if not isinstance(tag, str) or not tag:
            continue
        for category in mapping_categories:
            identity = (category, tag)
            if category in tags and identity not in seen:
                seen.add(identity)
                tags[category].append(tag)
    return tags


def prune_mappings(runner: IngestionStageRunner, *, proposed_mappings: List[dict], current_tags: List[str],
                   context_log: str = "", log_fn: Callable[[str], None] = print) -> PruningStageResult:
    """Pass 4: Consolidate proposed tags against the current ontology."""
    categories = ("who", "what", "when", "where", "why", "extra")

    if not proposed_mappings:
        return PruningStageResult(
            mappings=[],
            tags={cat: [] for cat in categories},
            cached=True,
            metrics={}
        )

    prompt = format_pruning_prompt(proposed_mappings, current_tags)

    result = runner.run(
        stage="pruning",
        prompt=prompt,
        expected_keys="mappings",
        validator=validate_pruning_response_generator(proposed_mappings),
        initial_temperature=0.0,
        max_tokens=pruning_max_tokens(len(proposed_mappings)),
        use_cache=True,
        context_log=context_log,
        request_label="pass_4_pruning",
        soft_final_validation=False,
    )

    data = extract_json_with_key(result.text, "mappings")
    metrics = data.pop("_metrics", None) if isinstance(data, dict) else None
    if metrics is None:
        metrics = {}

    retained_mappings = (
        data.get("mappings", [])
        if isinstance(data, dict)
        else []
    )
    final_tags = categorize_retained_mappings(retained_mappings)

    return PruningStageResult(
        mappings=retained_mappings,
        tags=final_tags,
        cached=result.cached,
        metrics=metrics,
    )
