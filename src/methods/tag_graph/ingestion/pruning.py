import json
from pathlib import Path
from typing import Callable, Dict, List, Any
from dataclasses import dataclass

from src.methods.tag_graph.ingestion.prompts import format_pruning_prompt
from src.methods.tag_graph.ingestion.validation import (
    validate_pruning_response_generator,
    normalize_pruned_response_dict,
    extract_json_with_key,
)
from src.methods.tag_graph.ingestion.stage_runner import IngestionStageRunner

@dataclass(frozen=True)
class PruningStageResult:
    tags: Dict[str, List[str]]
    cached: bool
    metrics: Dict[str, Any]


def prune_mappings(
    runner: IngestionStageRunner,
    *,
    proposed_mappings: List[dict],
    current_tags: List[str],
    context_log: str = "",
    log_fn: Callable[[str], None] = print,
) -> PruningStageResult:
    """Pass 4: Canonicalize proposed mappings and prune redundancies against current ontology."""
    categories = ("who", "what", "when", "where", "why", "extra")
    
    if not proposed_mappings:
        return PruningStageResult(
            tags={cat: [] for cat in categories},
            cached=True,
            metrics={}
        )

    prompt = format_pruning_prompt(proposed_mappings, current_tags)
    
    result = runner.run(
        stage="pruning",
        prompt=prompt,
        expected_keys=categories,
        validator=validate_pruning_response_generator(proposed_mappings),
        initial_temperature=0.0,
        max_tokens=8192,
        use_cache=True,
        context_log=context_log
    )

    data = extract_json_with_key(result.text, categories)
    metrics = data.pop("_metrics", None) if isinstance(data, dict) else None
    if metrics is None:
        metrics = {}

    normalize_pruned_response_dict(data)
    
    final_tags = {}
    for cat in categories:
        if isinstance(data, dict) and cat in data and isinstance(data[cat], list):
            final_tags[cat] = data[cat]
        else:
            final_tags[cat] = []

    return PruningStageResult(tags=final_tags, cached=result.cached, metrics=metrics)
