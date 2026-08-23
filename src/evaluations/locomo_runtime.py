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


global_metrics_lock = threading.Lock()


def run_locomo_ingestion(
    *,
    cases_to_run: Sequence[BenchmarkCase],
    base_out_dir: Path,
    create_llm_for_worker: Callable[[int], Any],
    provider: str,
    model: str,
    workers: int,
    rendering_mode: str,
    no_cache: bool = False,
    refresh_cache: bool = False,
    provider_attempts: int = 3,
    validation_attempts: int = 3,
    case_attempts: int = 3,
    retry_failed_cases_until_complete: bool = False,
    deferred_retry_config: DeferredRetryConfig | None = None,
    output: IngestionOutput | None = None,
    model_context_limit: int,
    model_output_limit: int,
) -> CaseRunSummary:
    """Orchestrates sequential or concurrent LoCoMo cases ingestion."""
    output = output or NullIngestionOutput()
    total_cases_count = len(cases_to_run)
    metrics: dict = {}
    adapter = LocomoAdapter()

    from src.evaluations.ingestion.decision_audit import validate_sidecars_for_resume
    from src.evaluations.ingestion.manifest import preflight_all_cases_for_resume

    preflight_all_cases_for_resume(
        cases_to_run,
        base_out_dir,
        adapter,
        provider=provider,
        model=model,
        rendering_mode=rendering_mode,
        input_modality="caption-augmented-text" if rendering_mode == "speaker_caption" else "text",
        note_identity_version="compact_v0",
        model_context_limit=model_context_limit,
        model_output_limit=model_output_limit,
    )
    validate_sidecars_for_resume(
        cases_to_run,
        base_out_dir,
        adapter,
    )

    output.run_started(
        benchmark="locomo",
        total_cases=total_cases_count,
        workers=workers,
        work_plan=build_resumable_work_plan(
            cases_to_run,
            case_dir_for=lambda case: (
                base_out_dir / adapter.output_case_name(case)
            ),
        ),
    )

    structural_failure_tracker = StructuralFailureTracker(
        failure_limit=8,
        abort_on_threshold=not retry_failed_cases_until_complete,
    )
    renderer = LocomoInteractionRenderer(mode=rendering_mode)

    def process_one_case_with_retries(case, case_idx, total, worker_id=None):
        resolved_worker_id = 0 if worker_id is None else worker_id
        llm = create_llm_for_worker(resolved_worker_id)
        case_name = adapter.output_case_name(case)
        case_dir = base_out_dir / case_name
        log_file_path = case_dir / "ingestion.log"
        case_dir.mkdir(parents=True, exist_ok=True)

        # Validate rendering mode resume mismatch before we start LLM calls
        prompt_hashes = get_locomo_four_pass_hashes()
        expected_model = getattr(llm, "model_name", getattr(llm, "model", "unknown"))
        validate_and_write_locomo_manifest(
            case_dir=case_dir,
            case_id=case.case_id,
            rendering_mode=rendering_mode,
            resume=True,
            prompt_hashes=prompt_hashes,
            provider=provider,
            model=expected_model,
            model_context_limit=model_context_limit,
            model_output_limit=model_output_limit,
        )

        with open(log_file_path, "a", encoding="utf-8") as log_file:
            log_file.write(f"\n\n===== INGEST RUN {datetime.now().isoformat()} =====\n")
            log_file.flush()

            def log_fn(msg: str):
                log_file.write(msg + "\n")
                log_file.flush()
                output.detail(msg)

            def on_retry(num, exc, wait_sec):
                output.case_retry(
                    case_id=case.case_id,
                    attempt=num + 1,
                    max_attempts=case_attempts,
                    wait_seconds=wait_sec,
                    worker_id=worker_id,
                    case_index=case_idx,
                    total=total,
                )

            def operation():
                total_sessions = len({
                    interaction.session_id
                    for interaction in case.interactions
                })
                progress_reporter = LocomoProgressReporter(
                    case_idx=case_idx,
                    total_cases=total,
                    worker_id=worker_id,
                    log_fn=log_fn,
                    total_sessions=total_sessions,
                    output=output,
                    provider_attempts=provider_attempts,
                    validation_attempts=validation_attempts,
                )
                
                runner = BenchmarkIngestionRunner(
                    pipeline_factory=make_locomo_pipeline_factory(
                        llm=llm,
                        structural_failure_tracker=structural_failure_tracker,
                        no_cache=no_cache,
                        refresh_cache=refresh_cache,
                        provider_attempts=provider_attempts,
                        validation_attempts=validation_attempts,
                        provider=provider,
                        rendering_mode=rendering_mode,
                        model_context_limit=model_context_limit,
                        model_output_limit=model_output_limit,
                    ),
                    store_factory=make_locomo_store_factory(output),
                    interaction_renderer=renderer,
                    config=BenchmarkIngestionConfig(
                        resume=True,
                        candidate_free_tag="system/no_memory_worthy_content"
                    ),
                    progress_reporter=progress_reporter,
                    cancel_event=structural_failure_tracker.fatal_event,
                    log_fn=log_fn
                )

                from src.evaluations.ingestion.manifest import IngestionManifest, write_ingestion_manifest, compute_config_fingerprint
                config_data = {
                    "provider": provider,
                    "model": model,
                    "rendering_mode": rendering_mode,
                    "prompt_hashes": get_locomo_four_pass_hashes(),
                    "note_identity_version": "compact_v0",
                    "model_context_limit": model_context_limit,
                    "model_output_limit": model_output_limit,
                }
                config_fingerprint = compute_config_fingerprint(config_data)

                manifest = IngestionManifest(
                    manifest_version=2,
                    benchmark="locomo",
                    case_id=case.case_id,
                    ingestion_mode="four-pass",
                    rendering_mode=rendering_mode,
                    input_modality="caption-augmented-text" if rendering_mode == "speaker_caption" else "text",
                    pipeline_version=FOUR_PASS_PIPELINE_VERSION,
                    prompt_hashes=get_locomo_four_pass_hashes(),
                    provider=provider,
                    model=model,
                    config_fingerprint=config_fingerprint,
                    note_identity_version="compact_v0",
                )
                write_ingestion_manifest(manifest, case_dir / "ingestion_manifest.json")

                result = runner.ingest_case(case, output_dir=case_dir)
                from src.evaluations.ingestion.diagnostics import collect_note_tags
                tags, _ = collect_note_tags(case_dir)
                
                with global_metrics_lock:
                    add_ingestion_metrics(metrics, result.metrics)

                result.metrics["ontology_size"] = len(tags)
                return result

            from src.evaluations.ingestion.retry import is_transient_exception
            retry_config = CaseRetryConfig(
                max_attempts=case_attempts,
            )
            return run_case_with_retry(
                operation,
                case_id=case.case_id,
                config=retry_config,
                is_transient_fn=is_transient_exception,
                on_retry=on_retry
            )

    def on_case_success(_case, result, completed, concurrent):
        output.case_completed(
            completed=completed,
            total=total_cases_count,
            case_id=result.case_id,
            turns=result.processed_count,
            tags=result.metrics.get("ontology_size", 0),
        )
        output.case_settled(case_id=result.case_id, succeeded=True)

    def on_case_failure(case, error, _completed, concurrent):
        disposition = classify_case_failure(error)
        if (
            not retry_failed_cases_until_complete
            and disposition is FailureDisposition.DEFER_CASE
        ):
            disposition = FailureDisposition.TERMINAL_CASE
        append_case_failure_disposition(
            base_out_dir / adapter.output_case_name(case),
            disposition=disposition,
            error=error,
        )
        if disposition is FailureDisposition.DEFER_CASE:
            return
        output.case_failed(
            case_id=case.case_id,
            error=error,
            fatal=disposition is FailureDisposition.FATAL_RUN,
            include_traceback=not concurrent,
        )

    execution_options = {
        "run_case": process_one_case_with_retries,
        "max_workers": workers,
        "metrics": metrics,
        "on_case_success": on_case_success,
        "on_case_failure": on_case_failure,
        "fail_fast": False,
        "is_fatal_exception": is_fatal_ingestion_exception,
        "cancel_event": structural_failure_tracker.fatal_event,
        "cancellation_state": structural_failure_tracker,
        "sequential_failure_message": (
            "Ingestion aborted due to case failure: {error}"
        ),
    }
    if retry_failed_cases_until_complete:
        outcome = run_cases_until_complete(
            cases_to_run,
            retry_config=deferred_retry_config,
            retry_state_path=base_out_dir / "_deferred_retry_state.json",
            output=output,
            **execution_options,
        )
    else:
        outcome = run_cases_concurrently(
            cases_to_run,
            **execution_options,
        )
        for failure in outcome.case_failures:
            output.case_settled(
                case_id=failure.case_id,
                succeeded=False,
            )
    final_metrics = {
        **outcome.summary.metrics,
        "structural_failures_total": structural_failure_tracker.total_failures,
        "structural_failures_by_stage": (
            structural_failure_tracker.failures_by_stage
        ),
    }
    return replace(outcome.summary, metrics=final_metrics)
