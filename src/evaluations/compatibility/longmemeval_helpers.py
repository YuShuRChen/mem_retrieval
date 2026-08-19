"""Retained LongMemEval helper APIs for experiment reproduction."""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping
from pathlib import Path
from typing import Callable, Optional, Tuple, Union

from src.evaluations.ingestion.artifacts import IngestionArtifactWriter
from src.evaluations.ingestion.cache import CasePromptCache
from src.evaluations.ingestion.pipeline_factory import NullCache, RefreshCache
from src.evaluations.longmemeval_runtime import (
    _process_one_case_impl,
    process_one_case,
    process_one_case_with_retries,
)
from src.methods.tag_graph.ingestion.circuit_breaker import (
    FatalRunError,
    StructuralFailureTracker,
    resolve_ingestion_stage,
)
from src.methods.tag_graph.ingestion.concepts import (
    extract_assistant_concepts as canonical_extract_assistant_concepts,
    extract_user_concepts as canonical_extract_user_concepts,
)
from src.methods.tag_graph.ingestion.errors import StructuralResponseError
from src.methods.tag_graph.ingestion.mapping import map_concepts
from src.methods.tag_graph.ingestion.pruning import prune_mappings
from src.methods.tag_graph.ingestion.stage_runner import IngestionStageRunner

structural_failure_tracker = StructuralFailureTracker(failure_limit=8)
fatal_run_event = structural_failure_tracker.fatal_event


def map_notes_to_sessions(case, case_dir: Path, note_identity_version: Optional[str] = None) -> dict[str, str]:
    from src.evaluations.longmemeval_runtime import map_notes_to_sessions as _impl
    return _impl(case, case_dir, note_identity_version)


class IngestionTrackerDict(MutableMapping):
    def __init__(self, tracker: StructuralFailureTracker):
        self._tracker = tracker

    def _resolve(self, key: str) -> str:
        if key in ("user_concepts", "assistant_concepts"):
            return "concepts"
        if key in self._tracker.STAGES:
            return key
        return resolve_ingestion_stage(key)

    def __getitem__(self, key: str) -> int:
        stage = self._resolve(key)
        return self._tracker.count(stage)

    def __setitem__(self, key: str, value: int) -> None:
        stage = self._resolve(key)
        with self._tracker._lock:
            self._tracker._counts[stage] = value
            self._tracker._total_failures = sum(
                self._tracker._counts.values()
            )

    def __delitem__(self, key: str) -> None:
        raise NotImplementedError("Cannot delete keys from IngestionTrackerDict")

    def __iter__(self):
        return iter(self._tracker.STAGES)

    def __len__(self):
        return len(self._tracker.STAGES)

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        try:
            self._resolve(key)
            return True
        except ValueError:
            return False

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Mapping):
            return NotImplemented
        return dict(self.items()) == dict(other.items())

    def items(self):
        return [(k, self._tracker.count(k)) for k in self._tracker.STAGES]


consecutive_structural_failures = IngestionTrackerDict(structural_failure_tracker)


def increment_consecutive_structural_failures(expected_key: str) -> None:
    stage = resolve_ingestion_stage(expected_key)
    structural_failure_tracker.record_structural_failure(stage)


def get_cache_path(prompt: str, cache_dir: Path) -> Path:
    return CasePromptCache(cache_dir).path_for(prompt)


def generate_with_retry_and_cache(
    llm,
    prompt: str,
    cache_path: Path,
    no_cache: bool,
    provider_errors: list,
    max_retries: int = 6,
    initial_temp: float = 0.0,
    max_tokens: int = 4096,
    validator: Callable[[dict], None] = None,
    context_log: str = "",
    log_fn: Callable[[str], None] = print,
    expected_key: Union[str, list, tuple] = None,
) -> Tuple[str, bool]:
    cache = CasePromptCache(cache_path.parent)
    artifact_writer = IngestionArtifactWriter(cache_path.parent)

    runner = IngestionStageRunner(
        llm=llm,
        cache=cache,
        artifact_writer=artifact_writer,
        structural_failure_tracker=structural_failure_tracker,
        log_fn=log_fn,
        provider_attempts=max_retries,
        validation_attempts=3,
    )

    stage = resolve_ingestion_stage(expected_key)

    result = runner.run(
        stage=stage,
        prompt=prompt,
        expected_keys=expected_key,
        validator=validator,
        initial_temperature=initial_temp,
        max_tokens=max_tokens,
        use_cache=not no_cache,
        context_log=context_log,
    )
    return result.text, result.cached


def extract_user_concepts(
    llm,
    user_text: str,
    history_context: str,
    case_dir: Path,
    no_cache: bool,
    provider_errors: list,
    context_log: str = "",
    log_fn: Callable[[str], None] = print,
    refresh_cache: bool = False,
) -> Tuple[list, bool]:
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
        validation_attempts=3,
    )

    res = canonical_extract_user_concepts(
        runner=runner,
        user_text=user_text,
        history_context=history_context,
        context_log=context_log,
        log_fn=log_fn,
    )
    return res.concepts, res.cached


def extract_assistant_concepts(
    llm,
    user_text: str,
    assistant_text: str,
    case_dir: Path,
    no_cache: bool,
    provider_errors: list,
    context_log: str = "",
    log_fn: Callable[[str], None] = print,
    refresh_cache: bool = False,
) -> Tuple[list, bool]:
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
        validation_attempts=3,
    )

    res = canonical_extract_assistant_concepts(
        runner=runner,
        user_text=user_text,
        assistant_text=assistant_text,
        context_log=context_log,
        log_fn=log_fn,
    )
    return res.concepts, res.cached


def map_concepts_to_proposed_tags(
    llm,
    candidates: list,
    current_tags: list,
    user_text: str,
    assistant_text: str,
    case_dir: Path,
    no_cache: bool,
    provider_errors: list,
    context_log: str = "",
    log_fn: Callable[[str], None] = print,
    refresh_cache: bool = False,
) -> Tuple[list, bool]:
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
        validation_attempts=3,
    )

    res = map_concepts(
        runner=runner,
        candidates=candidates,
        current_tags=current_tags,
        user_text=user_text,
        assistant_text=assistant_text,
        context_log=context_log,
        log_fn=log_fn,
    )

    return res.mappings, res.cached


def prune_and_canonicalize_tags(
    llm,
    proposed_mappings: list,
    current_tags: list,
    case_dir: Path,
    no_cache: bool,
    provider_errors: list,
    context_log: str = "",
    log_fn: Callable[[str], None] = print,
    refresh_cache: bool = False,
) -> Tuple[dict, bool]:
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
        validation_attempts=3,
    )

    res = prune_mappings(
        runner=runner,
        proposed_mappings=proposed_mappings,
        current_tags=current_tags,
        model_context_limit=65_536,
        model_output_limit=32_768,
        context_log=context_log,
        log_fn=log_fn,
    )

    return res.tags, res.cached
