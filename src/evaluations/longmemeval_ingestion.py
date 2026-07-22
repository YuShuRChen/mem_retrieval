import json
from pathlib import Path
from typing import Callable, Dict, List, Any

from src.methods.tag_graph.ingestion.contracts import TurnIngestionResult, TurnInput
from src.methods.tag_graph.ingestion.stage_runner import IngestionStageRunner
from src.methods.tag_graph.ingestion.pipeline import FourPassIngestionPipeline
from src.evaluations.ingestion_cache import CasePromptCache
from src.evaluations.ingestion_artifacts import IngestionArtifactWriter


class NullCache:
    """True no-cache: does not read and does not write."""
    def __init__(self, cache: CasePromptCache):
        self.cache = cache

    def path_for(self, prompt: str) -> Path:
        return self.cache.path_for(prompt)

    def get(self, prompt: str):
        return None

    def put(self, prompt: str, *, text: str, date, prompt_tokens, completion_tokens):
        return self.cache.path_for(prompt)

    def update_text(self, prompt: str, text: str):
        pass

    def delete(self, prompt: str):
        pass


class RefreshCache:
    """Refresh cache: ignores existing entries, but writes new responses to disk."""
    def __init__(self, cache: CasePromptCache):
        self.cache = cache

    def path_for(self, prompt: str) -> Path:
        return self.cache.path_for(prompt)

    def get(self, prompt: str):
        return None

    def put(self, prompt: str, *, text: str, date, prompt_tokens, completion_tokens):
        return self.cache.put(prompt, text=text, date=date, prompt_tokens=prompt_tokens, completion_tokens=completion_tokens)

    def update_text(self, prompt: str, text: str):
        self.cache.update_text(prompt, text)

    def delete(self, prompt: str):
        self.cache.delete(prompt)


def build_history_context(
    previous_user_text: str,
    previous_assistant_text: str,
) -> str:
    """Construct previous turn conversation history context."""
    if previous_user_text or previous_assistant_text:
        return f"User: {previous_user_text}\nAssistant: {previous_assistant_text}"
    return "None"


def build_conversation_text(
    user_text: str,
    assistant_text: str,
) -> str:
    """Format turn text to markdown for TagGraph saving."""
    out = f"### User\n{user_text}"
    if assistant_text:
        out += f"\n\n---\n\n### Assistant\n{assistant_text}"
    return out


def prepare_taggraph_response(
    tags: dict[str, list[str]],
) -> str:
    """Prepare raw categorized JSON tags to write to TagGraph."""
    flat_tags = {
        category: tags.get(category, [])
        for category in ("who", "what", "when", "where", "why", "extra")
    }
    flat_tags["summary"] = ""
    return json.dumps(flat_tags, indent=2)


def apply_candidate_free_policy(
    result: TurnIngestionResult,
    *,
    log_fn: Callable[[str], None],
    session_id: str,
    turn_num: int,
    warn_prefix: str,
    global_metrics_lock,
    GLOBAL_METRICS: dict
) -> dict[str, list[str]]:
    """Determine final tags, logging warning if candidates exist but no tags remain."""
    flat_tags = {
        category: result.tags.get(category, [])
        for category in ("who", "what", "when", "where", "why", "extra")
    }
    
    if not result.has_memory_worthy_content:
        with global_metrics_lock:
            GLOBAL_METRICS["turns_zero_surviving_tags"] += 1
        log_fn(
            f"  {warn_prefix} [WARNING] Session {session_id} Turn {turn_num} produced no tags. Falling back to 'system/no_memory_worthy_content'."
        )
        flat_tags["extra"] = ["system/no_memory_worthy_content"]
        
    return flat_tags


def update_global_ingestion_metrics(
    result: TurnIngestionResult,
    *,
    global_metrics_lock,
    GLOBAL_METRICS: dict,
    context_log: str = "",
    log_fn: Callable[[str], None] = print
) -> None:
    """Aggregate turn result metrics into global metrics counters exactly once."""
    if result.metrics:
        map_metrics = result.metrics.get("mapping", {})
        prune_metrics = result.metrics.get("pruning", {})
        
        with global_metrics_lock:
            if map_metrics:
                GLOBAL_METRICS["pass3_proposed"] += map_metrics.get("proposed", 0)
                GLOBAL_METRICS["pass3_retained"] += map_metrics.get("retained", 0)
                GLOBAL_METRICS["pass3_discarded"] += map_metrics.get("discarded", 0)
                GLOBAL_METRICS["pass3_expected"] += map_metrics.get("expected_candidates", 0)
                GLOBAL_METRICS["pass3_lost"] += map_metrics.get("lost_candidates", 0)
            if prune_metrics:
                GLOBAL_METRICS["pass4_proposed"] += prune_metrics.get("proposed", 0)
                GLOBAL_METRICS["pass4_retained"] += prune_metrics.get("retained", 0)
                GLOBAL_METRICS["pass4_discarded"] += prune_metrics.get("discarded", 0)

        discarded_p3 = map_metrics.get("discarded", 0) if map_metrics else 0
        lost_p3 = map_metrics.get("lost_candidates", 0) if map_metrics else 0
        if discarded_p3 > 0 or lost_p3 > 0:
            lost_ids = map_metrics.get("lost_candidate_ids", [])
            log_fn(
                f"  [{context_log}] [SOFT FALLBACK] Pass 3 Mappings: proposed={map_metrics.get('proposed', 0)}, retained={map_metrics.get('retained', 0)}, discarded={discarded_p3}. Expected candidates: {map_metrics.get('expected_candidates', 0)}, Lost: {lost_p3} {lost_ids}"
            )
        
        discarded_p4 = prune_metrics.get("discarded", 0) if prune_metrics else 0
        if discarded_p4 > 0:
            log_fn(
                f"  [{context_log}] [SOFT FALLBACK] Pass 4 Tags: proposed={prune_metrics.get('proposed', 0)}, retained={prune_metrics.get('retained', 0)}, discarded={discarded_p4}"
            )


def create_case_ingestion_pipeline(
    *,
    llm,
    case_dir: Path,
    log_fn: Callable[[str], None],
    structural_failure_tracker,
    no_cache: bool = False,
    refresh_cache: bool = False,
) -> FourPassIngestionPipeline:
    """Wire evaluations resources and cache configurations into the turn pipeline."""
    cache = CasePromptCache(case_dir)
    if no_cache:
        cache = NullCache(cache)
    elif refresh_cache:
        cache = RefreshCache(cache)
        
    artifact_writer = IngestionArtifactWriter(case_dir)

    runner = IngestionStageRunner(
        llm=llm,
        cache=cache,
        artifact_writer=artifact_writer,
        structural_failure_tracker=structural_failure_tracker,
        log_fn=log_fn,
        provider_attempts=6,
        validation_attempts=3
    )
    return FourPassIngestionPipeline(
        runner=runner,
        log_fn=log_fn
    )
