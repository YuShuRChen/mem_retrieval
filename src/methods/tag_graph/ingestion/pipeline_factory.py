"""Construct the TagGraph four-pass extraction pipeline."""

from pathlib import Path
from typing import Callable, Optional

from src.methods.tag_graph.ingestion.artifacts import IngestionArtifactWriter
from src.methods.tag_graph.ingestion.cache import CasePromptCache
from src.methods.tag_graph.ingestion.contracts import FOUR_PASS_PIPELINE_VERSION
from src.methods.tag_graph.ingestion.pipeline import FourPassIngestionPipeline
from src.methods.tag_graph.ingestion.stage_runner import IngestionStageRunner


class NullCache:
    """True no-cache: does not read and does not write."""
    def __init__(self, cache: CasePromptCache):
        self.cache = cache

    def path_for(self, prompt: str, **kwargs) -> Path:
        return self.cache.path_for(prompt, stage=kwargs.get("stage"))

    def get(self, prompt: str, **kwargs):
        return None

    def put(self, prompt: str, **kwargs):
        return self.cache.path_for(prompt, stage=kwargs.get("stage"))

    def update_text(self, prompt: str, text: str, **kwargs):
        pass

    def delete(self, prompt: str, **kwargs):
        self.cache.delete(prompt, stage=kwargs.get("stage"))


class RefreshCache:
    """Refresh cache: ignores existing entries, but writes new responses to disk."""
    def __init__(self, cache: CasePromptCache):
        self.cache = cache

    def path_for(self, prompt: str, **kwargs) -> Path:
        return self.cache.path_for(prompt, stage=kwargs.get("stage"))

    def get(self, prompt: str, **kwargs):
        return None

    def put(self, prompt: str, **kwargs):
        return self.cache.put(
            prompt,
            text=kwargs.get("text"),
            date=kwargs.get("date"),
            prompt_tokens=kwargs.get("prompt_tokens"),
            completion_tokens=kwargs.get("completion_tokens"),
            stage=kwargs.get("stage"),
        )

    def update_text(self, prompt: str, text: str, **kwargs):
        self.cache.update_text(prompt, text, stage=kwargs.get("stage"))

    def delete(self, prompt: str, **kwargs):
        self.cache.delete(prompt, stage=kwargs.get("stage"))


def create_case_ingestion_pipeline(
    *,
    llm,
    case_dir: Path,
    log_fn: Callable[[str], None],
    structural_failure_tracker,
    model_context_limit: int,
    model_output_limit: int,
    no_cache: bool = False,
    refresh_cache: bool = False,
    provider_attempts: int = 3,
    validation_attempts: int = 3,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    pipeline_version: Optional[str] = FOUR_PASS_PIPELINE_VERSION,
    rendering_mode: Optional[str] = "default",
    sleep_fn: Optional[Callable[[float], None]] = None,
    retry_extraction_failures: bool = False,
    fallback_exhausted_extraction_to_empty: bool = False,
) -> FourPassIngestionPipeline:
    """Wire evaluations resources and cache configurations into the turn pipeline."""
    cache = CasePromptCache(
        case_dir,
        provider=provider,
        model=model or getattr(llm, "model_name", getattr(llm, "model", "unknown")),
        pipeline_version=pipeline_version,
        rendering_mode=rendering_mode,
    )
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
        provider_attempts=provider_attempts,
        validation_attempts=validation_attempts,
        sleep_fn=sleep_fn,
        retry_extraction_failures=retry_extraction_failures,
        fallback_exhausted_extraction_to_empty=(
            fallback_exhausted_extraction_to_empty
        ),
    )
    return FourPassIngestionPipeline(
        runner=runner,
        model_context_limit=model_context_limit,
        model_output_limit=model_output_limit,
        log_fn=log_fn
    )
