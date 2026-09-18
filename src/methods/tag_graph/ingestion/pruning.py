"""Pass 4: Consolidate proposed tags against the current ontology using similarity-group resolution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Sequence

from src.methods.tag_graph.ingestion.group_resolution import resolve_tag_groups
from src.methods.tag_graph.ingestion.stage_runner import IngestionStageRunner
from src.methods.tag_graph.ingestion.tag_grouping import build_tag_resolution_groups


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


def prune_mappings(
    runner: IngestionStageRunner,
    *,
    proposed_mappings: Sequence[dict],
    current_tags: Sequence[str],
    model_context_limit: int,
    model_output_limit: int,
    context_log: str = "",
    log_fn: Callable[[str], None] = print,
) -> PruningStageResult:
    """Pass 4: Consolidate proposed tags against the current ontology using tag similarity groups."""
    categories = ("who", "what", "when", "where", "why", "extra")

    if not proposed_mappings:
        return PruningStageResult(
            mappings=[],
            tags={cat: [] for cat in categories},
            cached=True,
            metrics={},
        )

    groups = build_tag_resolution_groups(
        proposed_mappings=proposed_mappings,
        current_tags=current_tags,
    )

    res = resolve_tag_groups(
        groups=groups,
        proposed_mappings=proposed_mappings,
        current_tags=current_tags,
        stage_runner=runner,
        model_context_limit=model_context_limit,
        model_output_limit=model_output_limit,
        context_log=context_log,
    )

    final_tags = categorize_retained_mappings(res.mappings)

    return PruningStageResult(
        mappings=res.mappings,
        tags=final_tags,
        cached=res.cached,
        metrics=res.metrics,
    )
