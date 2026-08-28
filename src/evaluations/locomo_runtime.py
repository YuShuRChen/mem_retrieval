import json
import time
import threading
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from src.evaluations.benchmarking.contracts import (
    BenchmarkCase,
    IngestionCaseResult,
)
from src.evaluations.benchmarks.locomo import LocomoAdapter
from src.evaluations.ingestion.runner import (
    BenchmarkIngestionRunner,
    BenchmarkIngestionConfig,
)
from src.evaluations.ingestion.taggraph_store import FileTagGraphStore
from src.evaluations.ingestion.pipeline_factory import create_case_ingestion_pipeline
from src.methods.tag_graph.ingestion.contracts import FOUR_PASS_PIPELINE_VERSION
from src.evaluations.ingestion.diagnostics import analyze_case_directory
from src.evaluations.ingestion.metrics import add_ingestion_metrics
from src.evaluations.ingestion.retry import CaseRetryConfig, run_case_with_retry
from src.evaluations.benchmarking.runtime_contracts import CaseRunSummary
from src.evaluations.ingestion.concurrent_runtime import run_cases_concurrently
from src.evaluations.ingestion.deferred_runtime import (
    DeferredRetryConfig,
    run_cases_until_complete,
)
from src.evaluations.ingestion.errors import (
    FatalIngestionRunError as FatalRunError,
    is_fatal_ingestion_exception,
)
from src.evaluations.ingestion.failure_policy import (
    FailureDisposition,
    classify_case_failure,
)
from src.evaluations.ingestion.failure_reporting import (
    append_case_failure_disposition,
)
from src.evaluations.ingestion.locomo_rendering import LocomoInteractionRenderer
from src.methods.tag_graph.ingestion.circuit_breaker import StructuralFailureTracker
from src.evaluations.ingestion.output import (
    IngestionOutput,
    NullIngestionOutput,
)
from src.evaluations.ingestion.resume_progress import (
    build_resumable_work_plan,
)
from src.evaluations.longmemeval_runtime import (
    LongMemEvalProgressReporter,
)


class LocomoProgressReporter(LongMemEvalProgressReporter):
    """Render LoCoMo progress with the shared hierarchical dashboard."""


def make_locomo_pipeline_factory(
    llm,
    structural_failure_tracker,
    no_cache: bool = False,
    refresh_cache: bool = False,
    provider_attempts: int = 3,
    validation_attempts: int = 3,
    provider: Optional[str] = None,
    rendering_mode: Optional[str] = "speaker_caption",
    sleep_fn: Optional[Callable[[float], None]] = None,
    *,
    model_context_limit: int,
    model_output_limit: int,
) -> Callable[[Path, Callable[[str], None]], Any]:
    """Create a case pipeline factory closure."""
    return lambda case_dir, log_fn: create_case_ingestion_pipeline(
        llm=llm,
        case_dir=case_dir,
        log_fn=log_fn,
        structural_failure_tracker=structural_failure_tracker,
        no_cache=no_cache,
        refresh_cache=refresh_cache,
        provider_attempts=provider_attempts,
        validation_attempts=validation_attempts,
        provider=provider,
        model=getattr(llm, "model_name", getattr(llm, "model", "unknown")),
        pipeline_version=FOUR_PASS_PIPELINE_VERSION,
        rendering_mode=rendering_mode,
        sleep_fn=sleep_fn,
        model_context_limit=model_context_limit,
        model_output_limit=model_output_limit,
    )


def make_locomo_store_factory(
    output: IngestionOutput | None = None,
) -> Callable[[Path], FileTagGraphStore]:
    """Create a TagGraph store factory."""
    return lambda case_dir: FileTagGraphStore(case_dir, output=output)


def get_locomo_four_pass_hashes() -> dict:
    """Compatibility name for the shared four-pass prompt fingerprint."""

    from src.evaluations.ingestion.manifest import extraction_prompt_hashes

    return extraction_prompt_hashes()


def validate_and_write_locomo_manifest(
    case_dir: Path,
    case_id: str,
    rendering_mode: str,
    resume: bool,
    prompt_hashes: dict,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    *,
    model_context_limit: int,
    model_output_limit: int,
) -> None:
    """Validate manifest details for resume protections, and update them."""
    for field_name, value in [("model_context_limit", model_context_limit), ("model_output_limit", model_output_limit)]:
        if type(value) is not int:
            raise TypeError(f"validate_and_write_locomo_manifest requires int for {field_name}, got {type(value).__name__}")
        if value <= 0:
            raise ValueError(f"validate_and_write_locomo_manifest requires positive integer for {field_name}, got {value}")

    manifest_path = case_dir / "ingestion_manifest.json"
    has_notes = len([p for p in case_dir.glob("*.md") if p.is_file() and p.name != "ontology.md"]) > 0

    expected_modality = "caption-augmented-text" if rendering_mode == "speaker_caption" else "text"

    config_data = {
        "provider": provider,
        "model": model,
        "rendering_mode": rendering_mode,
        "prompt_hashes": prompt_hashes,
        "note_identity_version": "compact_v0",
        "model_context_limit": model_context_limit,
        "model_output_limit": model_output_limit,
    }
    from src.evaluations.ingestion.manifest import (
        compatible_extraction_prompt_hashes,
        compute_config_fingerprint,
        read_ingestion_manifest,
        validate_manifest_for_resume,
    )
    expected_fingerprint = compute_config_fingerprint(config_data)

    if has_notes:
        if not manifest_path.exists():
            if resume:
                raise ValueError(f"Resume rejected: case {case_id} has notes but lacks a manifest.")
            existing_mode = "incompatible"
        else:
            try:
                manifest = read_ingestion_manifest(manifest_path)
                if resume:
                    validate_manifest_for_resume(
                        manifest,
                        expected_benchmark="locomo",
                        expected_mode="four-pass",
                        expected_case_id=case_id,
                        expected_provider=provider,
                        expected_model=model,
                        expected_pipeline_version=FOUR_PASS_PIPELINE_VERSION,
                        expected_hashes=prompt_hashes,
                        expected_config_fingerprint=expected_fingerprint,
                        expected_note_identity_version="compact_v0",
                        compatible_prompt_hashes=(
                            compatible_extraction_prompt_hashes()
                        ),
                    )
                    if manifest.rendering_mode != rendering_mode:
                        raise ValueError(
                            f"Resume rejected: case {case_id} has mismatching rendering mode (existing: {manifest.rendering_mode}, expected: {rendering_mode})"
                        )
                    if manifest.input_modality != expected_modality:
                        raise ValueError(
                            f"Resume rejected: case {case_id} has mismatching input modality (existing: {manifest.input_modality}, expected: {expected_modality})"
                        )
                existing_mode = manifest.rendering_mode
            except Exception as e:
                if resume:
                    raise ValueError(f"Resume rejected: {e}")
                existing_mode = "incompatible"

        if existing_mode != rendering_mode or existing_mode == "incompatible":
            if not resume:
                for p in case_dir.glob("*.md"):
                    if p.is_file() and p.name != "ontology.md":
                        p.unlink(missing_ok=True)
                manifest_path.unlink(missing_ok=True)

    from src.evaluations.ingestion.manifest import (
        IngestionManifest,
        write_ingestion_manifest,
    )

    manifest = IngestionManifest(
        manifest_version=2,
        benchmark="locomo",
        case_id=case_id,
        ingestion_mode="four-pass",
        rendering_mode=rendering_mode,
        input_modality=expected_modality,
        pipeline_version=FOUR_PASS_PIPELINE_VERSION,
        prompt_hashes=prompt_hashes,
        provider=provider,
        model=model,
        config_fingerprint=expected_fingerprint,
        note_identity_version="compact_v0",
    )
    case_dir.mkdir(parents=True, exist_ok=True)
    write_ingestion_manifest(manifest, manifest_path)


from src.evaluations.ingestion.four_pass_runtime import (
    FourPassBenchmarkPolicy,
    run_four_pass_ingestion,
)


def make_locomo_four_pass_policy(
    rendering_mode: str = "speaker_caption",
) -> FourPassBenchmarkPolicy:
    """Create benchmark policy for LoCoMo four-pass ingestion."""
    renderer = LocomoInteractionRenderer(mode=rendering_mode)
    input_modality = (
        "caption-augmented-text"
        if rendering_mode == "speaker_caption"
        else "text"
    )
    return FourPassBenchmarkPolicy(
        benchmark="locomo",
        adapter=LocomoAdapter(),
        progress_reporter_factory=LocomoProgressReporter,
        input_modality=input_modality,
        rendering_mode=rendering_mode,
        note_identity_version="compact_v0",
        pipeline_factory_creator=make_locomo_pipeline_factory,
        store_factory_creator=make_locomo_store_factory,
        manifest_validator=validate_and_write_locomo_manifest,
        prompt_hashes_fn=get_locomo_four_pass_hashes,
        interaction_renderer=renderer,
    )


def run_locomo_ingestion(
    *,
    context: Optional[Any] = None,
    cases_to_run: Optional[Sequence[BenchmarkCase]] = None,
    base_out_dir: Optional[Path] = None,
    create_llm_for_worker: Optional[Callable[[int], Any]] = None,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    workers: Optional[int] = None,
    rendering_mode: Optional[str] = None,
    no_cache: bool = False,
    refresh_cache: bool = False,
    provider_attempts: int = 3,
    validation_attempts: int = 3,
    case_attempts: int = 3,
    retry_failed_cases_until_complete: bool = False,
    deferred_retry_config: DeferredRetryConfig | None = None,
    output: IngestionOutput | None = None,
    model_context_limit: Optional[int] = None,
    model_output_limit: Optional[int] = None,
) -> CaseRunSummary:
    """Orchestrates sequential or concurrent LoCoMo cases ingestion.

    Delegates execution to shared four_pass_runtime with fail_fast=False and
    is_fatal_exception=is_fatal_ingestion_exception.
    """
    if context is None and (model is None or not str(model).strip()):
        raise ValueError("model is required")

    resolved_rendering = (
        rendering_mode
        if rendering_mode is not None
        else (
            context.runtime_options.get("rendering_mode", "speaker_caption")
            if context is not None
            else "speaker_caption"
        )
    )
    policy = make_locomo_four_pass_policy(rendering_mode=resolved_rendering)

    return run_four_pass_ingestion(
        context=context,
        policy=policy,
        cases_to_run=cases_to_run,
        base_out_dir=base_out_dir,
        create_llm_for_worker=create_llm_for_worker,
        provider=provider,
        model=model,
        workers=workers,
        rendering_mode=resolved_rendering,
        no_cache=no_cache,
        refresh_cache=refresh_cache,
        provider_attempts=provider_attempts,
        validation_attempts=validation_attempts,
        case_attempts=case_attempts,
        retry_failed_cases_until_complete=retry_failed_cases_until_complete,
        deferred_retry_config=deferred_retry_config,
        output=output,
        model_context_limit=model_context_limit,
        model_output_limit=model_output_limit,
        concurrent_runner=run_cases_concurrently,
        deferred_runner=run_cases_until_complete,
        structural_tracker_creator=StructuralFailureTracker,
    )
