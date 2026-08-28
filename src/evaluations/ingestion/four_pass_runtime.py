"""Unified four-pass ingestion runtime orchestrating case execution across benchmarks."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Mapping, Optional, Sequence

from src.evaluations.benchmarking.adapter import BenchmarkAdapter
from src.evaluations.benchmarking.contracts import (
    BenchmarkCase,
    IngestionCaseResult,
)
from src.evaluations.benchmarking.runtime_contracts import CaseRunSummary
from src.evaluations.ingestion.concurrent_runtime import run_cases_concurrently
from src.evaluations.ingestion.decision_audit import validate_sidecars_for_resume
from src.evaluations.ingestion.deferred_runtime import (
    DeferredRetryConfig,
    run_cases_until_complete,
)
from src.evaluations.ingestion.diagnostics import collect_note_tags
from src.evaluations.ingestion.errors import (
    FatalIngestionRunError,
    is_fatal_ingestion_exception,
)
from src.evaluations.ingestion.failure_policy import (
    FailureDisposition,
    classify_case_failure,
)
from src.evaluations.ingestion.failure_reporting import (
    append_case_failure_disposition,
)
from src.evaluations.ingestion.manifest import (
    IngestionManifest,
    compatible_extraction_prompt_hashes,
    compute_config_fingerprint,
    extraction_prompt_hashes,
    preflight_all_cases_for_resume,
    read_ingestion_manifest,
    validate_manifest_for_resume,
    write_ingestion_manifest,
)
from src.evaluations.ingestion.metrics import add_ingestion_metrics
from src.evaluations.ingestion.output import (
    IngestionOutput,
    NullIngestionOutput,
)
from src.evaluations.ingestion.pipeline_factory import create_case_ingestion_pipeline
from src.evaluations.ingestion.protocols import IngestionProgressReporter
from src.evaluations.ingestion.rendering import InteractionRenderer
from src.evaluations.ingestion.resume_progress import build_resumable_work_plan
from src.evaluations.ingestion.retry import (
    CaseRetryConfig,
    is_transient_exception,
    run_case_with_retry,
)
from src.evaluations.ingestion.runner import (
    BenchmarkIngestionConfig,
    BenchmarkIngestionRunner,
)
from src.evaluations.ingestion.taggraph_store import FileTagGraphStore
from src.methods.tag_graph.ingestion.circuit_breaker import StructuralFailureTracker
from src.methods.tag_graph.ingestion.contracts import FOUR_PASS_PIPELINE_VERSION

if TYPE_CHECKING:
    from src.evaluations.ingestion.specs import IngestionRuntimeContext

global_metrics_lock = threading.Lock()


@dataclass(frozen=True)
class FourPassBenchmarkPolicy:
    """Encapsulates benchmark-specific configuration and hooks for four-pass ingestion."""

    benchmark: str
    adapter: BenchmarkAdapter
    progress_reporter_factory: Callable[..., Any]
    input_modality: str = "text"
    rendering_mode: str = "default"
    note_identity_version: str = "compact_v0"
    pipeline_factory_creator: Optional[Callable[..., Any]] = None
    store_factory_creator: Optional[Callable[..., Any]] = None
    manifest_validator: Optional[Callable[..., None]] = None
    prompt_hashes_fn: Optional[Callable[[], dict]] = None
    interaction_renderer: Optional[InteractionRenderer] = None


def validate_and_write_four_pass_manifest(
    *,
    benchmark: str,
    case_dir: Path,
    case_id: str,
    rendering_mode: str = "default",
    input_modality: str = "text",
    resume: bool = True,
    prompt_hashes: dict,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    note_identity_version: str = "compact_v0",
    model_context_limit: int,
    model_output_limit: int,
) -> None:
    """Validate manifest details for resume protections, and update them."""
    for field_name, value in [
        ("model_context_limit", model_context_limit),
        ("model_output_limit", model_output_limit),
    ]:
        if type(value) is not int:
            raise TypeError(
                f"validate_and_write_four_pass_manifest requires int for {field_name}, got {type(value).__name__}"
            )
        if value <= 0:
            raise ValueError(
                f"validate_and_write_four_pass_manifest requires positive integer for {field_name}, got {value}"
            )

    manifest_path = case_dir / "ingestion_manifest.json"
    has_notes = len([p for p in case_dir.glob("*.md") if p.is_file() and p.name != "ontology.md"]) > 0

    config_data = {
        "provider": provider,
        "model": model,
        "rendering_mode": rendering_mode,
        "prompt_hashes": prompt_hashes,
        "note_identity_version": note_identity_version,
        "model_context_limit": model_context_limit,
        "model_output_limit": model_output_limit,
    }
    import src.evaluations.ingestion.manifest as manifest_module
    expected_fingerprint = manifest_module.compute_config_fingerprint(config_data)

    if has_notes:
        if not manifest_path.exists():
            if resume:
                raise ValueError(f"Resume rejected: case {case_id} has notes but lacks a manifest.")
            existing_mode = "incompatible"
        else:
            try:
                manifest = manifest_module.read_ingestion_manifest(manifest_path)
                if resume:
                    manifest_module.validate_manifest_for_resume(
                        manifest,
                        expected_benchmark=benchmark,
                        expected_mode="four-pass",
                        expected_case_id=case_id,
                        expected_provider=provider,
                        expected_model=model,
                        expected_pipeline_version=FOUR_PASS_PIPELINE_VERSION,
                        expected_hashes=prompt_hashes,
                        expected_config_fingerprint=expected_fingerprint,
                        expected_note_identity_version=note_identity_version,
                        compatible_prompt_hashes=manifest_module.compatible_extraction_prompt_hashes(),
                    )
                    if manifest.rendering_mode != rendering_mode:
                        raise ValueError(
                            f"Resume rejected: case {case_id} has mismatching rendering mode (existing: {manifest.rendering_mode}, expected: {rendering_mode})"
                        )
                    if manifest.input_modality != input_modality:
                        raise ValueError(
                            f"Resume rejected: case {case_id} has mismatching input modality (existing: {manifest.input_modality}, expected: {input_modality})"
                        )
                existing_mode = manifest.ingestion_mode
            except Exception as e:
                if resume:
                    raise ValueError(f"Resume rejected: {e}") from e
                existing_mode = "incompatible"

        if existing_mode != "four-pass" or existing_mode == "incompatible":
            if not resume:
                for p in case_dir.glob("*.md"):
                    if p.is_file() and p.name != "ontology.md":
                        p.unlink(missing_ok=True)
                manifest_path.unlink(missing_ok=True)

    manifest = manifest_module.IngestionManifest(
        manifest_version=2,
        benchmark=benchmark,
        case_id=case_id,
        ingestion_mode="four-pass",
        rendering_mode=rendering_mode,
        input_modality=input_modality,
        pipeline_version=FOUR_PASS_PIPELINE_VERSION,
        prompt_hashes=prompt_hashes,
        provider=provider,
        model=model,
        config_fingerprint=expected_fingerprint,
        note_identity_version=note_identity_version,
    )
    case_dir.mkdir(parents=True, exist_ok=True)
    manifest_module.write_ingestion_manifest(manifest, manifest_path)


def make_four_pass_pipeline_factory(
    llm: Any,
    structural_failure_tracker: StructuralFailureTracker,
    no_cache: bool = False,
    refresh_cache: bool = False,
    provider_attempts: int = 3,
    validation_attempts: int = 3,
    provider: Optional[str] = None,
    rendering_mode: Optional[str] = "default",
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


def make_four_pass_store_factory(
    output: IngestionOutput | None = None,
) -> Callable[[Path], FileTagGraphStore]:
    """Create a TagGraph store factory."""
    return lambda case_dir: FileTagGraphStore(case_dir, output=output)


def run_four_pass_ingestion(
    *,
    context: Optional[IngestionRuntimeContext] = None,
    policy: Optional[FourPassBenchmarkPolicy] = None,
    cases_to_run: Optional[Sequence[BenchmarkCase]] = None,
    base_out_dir: Optional[Path] = None,
    create_llm_for_worker: Optional[Callable[[int], Any]] = None,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    workers: Optional[int] = None,
    adapter: Optional[BenchmarkAdapter] = None,
    rendering_mode: Optional[str] = None,
    interaction_renderer: Optional[InteractionRenderer] = None,
    input_modality: Optional[str] = None,
    progress_reporter_factory: Optional[Callable[..., IngestionProgressReporter]] = None,
    pipeline_factory_creator: Optional[Callable[..., Callable[[Path, Callable[[str], None]], Any]]] = None,
    store_factory_creator: Optional[Callable[..., Callable[[Path], FileTagGraphStore]]] = None,
    manifest_validator: Optional[Callable[..., None]] = None,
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
    sleep_fn: Optional[Callable[[float], None]] = None,
    prompt_hashes_fn: Optional[Callable[[], dict]] = None,
    note_identity_version: Optional[str] = None,
    concurrent_runner: Optional[Callable[..., Any]] = None,
    deferred_runner: Optional[Callable[..., Any]] = None,
    structural_tracker_creator: Optional[Callable[..., StructuralFailureTracker]] = None,
) -> CaseRunSummary:
    """Orchestrates case-level concurrency and retries for four-pass ingestion."""
    if policy is not None:
        adapter = adapter or policy.adapter
        rendering_mode = rendering_mode or policy.rendering_mode
        input_modality = input_modality or policy.input_modality
        note_identity_version = note_identity_version or policy.note_identity_version
        progress_reporter_factory = progress_reporter_factory or policy.progress_reporter_factory
        pipeline_factory_creator = pipeline_factory_creator or policy.pipeline_factory_creator
        store_factory_creator = store_factory_creator or policy.store_factory_creator
        manifest_validator = manifest_validator or policy.manifest_validator
        prompt_hashes_fn = prompt_hashes_fn or policy.prompt_hashes_fn
        interaction_renderer = interaction_renderer or policy.interaction_renderer

    if context is not None:
        from src.evaluations.cli_contracts import CacheMode
        from src.evaluations.ingestion.deferred_runtime import (
            DEFAULT_DEFERRED_BACKOFF_MULTIPLIER,
            DEFAULT_DEFERRED_INITIAL_WAIT_SECONDS,
            DEFAULT_DEFERRED_MAX_ATTEMPTS,
            DEFAULT_DEFERRED_MAX_WAIT_SECONDS,
        )

        cases_to_run = cases_to_run if cases_to_run is not None else context.load_selected_cases()
        base_out_dir = base_out_dir if base_out_dir is not None else context.output_root
        create_llm_for_worker = create_llm_for_worker or context.create_llm_for_worker
        provider = provider or context.provider
        model = model or context.model
        workers = workers if workers is not None else context.total_workers
        output = output or context.output
        no_cache = no_cache or (context.cache_mode == CacheMode.DISABLED)
        refresh_cache = refresh_cache or (context.cache_mode == CacheMode.REFRESH)
        provider_attempts = context.provider_attempts if provider_attempts == 3 else provider_attempts
        validation_attempts = context.validation_attempts if validation_attempts == 3 else validation_attempts
        case_attempts = context.case_attempts if case_attempts == 3 else case_attempts
        retry_failed_cases_until_complete = retry_failed_cases_until_complete or bool(
            context.runtime_options.get("retry_failed_cases_until_complete", False)
        )
        if deferred_retry_config is None:
            deferred_retry_config = DeferredRetryConfig(
                initial_wait_seconds=float(
                    context.runtime_options.get(
                        "deferred_initial_wait_seconds",
                        DEFAULT_DEFERRED_INITIAL_WAIT_SECONDS,
                    )
                ),
                backoff_multiplier=float(
                    context.runtime_options.get(
                        "deferred_backoff_multiplier",
                        DEFAULT_DEFERRED_BACKOFF_MULTIPLIER,
                    )
                ),
                max_wait_seconds=float(
                    context.runtime_options.get(
                        "deferred_max_wait_seconds",
                        DEFAULT_DEFERRED_MAX_WAIT_SECONDS,
                    )
                ),
                max_attempts=int(
                    context.runtime_options.get(
                        "deferred_max_attempts",
                        DEFAULT_DEFERRED_MAX_ATTEMPTS,
                    )
                ),
            )
        if model_context_limit is None and "model_context_limit" in context.runtime_options:
            model_context_limit = int(context.runtime_options["model_context_limit"])
        if model_output_limit is None and "model_output_limit" in context.runtime_options:
            model_output_limit = int(context.runtime_options["model_output_limit"])
        if rendering_mode is None and "rendering_mode" in context.runtime_options:
            rendering_mode = str(context.runtime_options["rendering_mode"])

    rendering_mode = rendering_mode or "default"
    input_modality = input_modality or "text"
    note_identity_version = note_identity_version or "compact_v0"
    workers = 1 if workers is None else workers
    output = output or NullIngestionOutput()

    if adapter is None:
        raise ValueError("adapter is required")
    if cases_to_run is None:
        raise ValueError("cases_to_run is required")
    if base_out_dir is None:
        raise ValueError("base_out_dir is required")
    if create_llm_for_worker is None:
        raise ValueError("create_llm_for_worker is required")
    if model is None or not str(model).strip():
        raise ValueError("model is required")
    if provider is None or not str(provider).strip():
        raise ValueError("provider is required")
    if model_context_limit is None or model_output_limit is None:
        raise ValueError("model_context_limit and model_output_limit are required")

    total_cases_count = len(cases_to_run)
    metrics: dict = {}
    benchmark_name = adapter.name

    preflight_all_cases_for_resume(
        cases_to_run,
        base_out_dir,
        adapter,
        provider=provider,
        model=model,
        rendering_mode=rendering_mode,
        input_modality=input_modality,
        note_identity_version=note_identity_version,
        model_context_limit=model_context_limit,
        model_output_limit=model_output_limit,
    )
    validate_sidecars_for_resume(
        cases_to_run,
        base_out_dir,
        adapter,
    )

    output.run_started(
        benchmark=benchmark_name,
        total_cases=total_cases_count,
        workers=workers,
        work_plan=build_resumable_work_plan(
            cases_to_run,
            case_dir_for=lambda case: (
                base_out_dir / adapter.output_case_name(case)
            ),
        ),
    )

    tracker_factory = structural_tracker_creator or StructuralFailureTracker
    structural_failure_tracker = tracker_factory(
        failure_limit=8,
        abort_on_threshold=not retry_failed_cases_until_complete,
    )

    resolved_prompt_hashes = prompt_hashes_fn() if prompt_hashes_fn else extraction_prompt_hashes()

    def process_one_case_with_retries(case: BenchmarkCase, case_idx: int, total: int, worker_id: int | None = None):
        resolved_worker_id = 0 if worker_id is None else worker_id
        llm = create_llm_for_worker(resolved_worker_id)
        case_name = adapter.output_case_name(case)
        case_dir = base_out_dir / case_name
        log_file_path = case_dir / "ingestion.log"
        case_dir.mkdir(parents=True, exist_ok=True)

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
                progress_reporter = None
                if progress_reporter_factory is not None:
                    total_sessions = len({
                        interaction.session_id
                        for interaction in getattr(case, "interactions", ())
                    })
                    try:
                        progress_reporter = progress_reporter_factory(
                            case_idx=case_idx,
                            total_cases=total,
                            worker_id=worker_id,
                            log_fn=log_fn,
                            total_sessions=total_sessions,
                            output=output,
                            provider_attempts=provider_attempts,
                            validation_attempts=validation_attempts,
                        )
                    except TypeError:
                        progress_reporter = progress_reporter_factory(
                            case_idx=case_idx,
                            total_cases=total,
                            worker_id=worker_id,
                            log_fn=log_fn,
                            output=output,
                        )
                    except TypeError:
                        progress_reporter = progress_reporter_factory(
                            case_idx=case_idx,
                            total_cases=total,
                            worker_id=worker_id,
                            log_fn=log_fn,
                            output=output,
                        )

                if pipeline_factory_creator is not None:
                    factory_kwargs = {
                        "llm": llm,
                        "structural_failure_tracker": structural_failure_tracker,
                        "no_cache": no_cache,
                        "refresh_cache": refresh_cache,
                        "provider_attempts": provider_attempts,
                        "validation_attempts": validation_attempts,
                        "provider": provider,
                        "model_context_limit": model_context_limit,
                        "model_output_limit": model_output_limit,
                    }
                    if rendering_mode != "default":
                        factory_kwargs["rendering_mode"] = rendering_mode
                    if sleep_fn is not None:
                        factory_kwargs["sleep_fn"] = sleep_fn
                    try:
                        p_factory = pipeline_factory_creator(**factory_kwargs)
                    except TypeError:
                        factory_kwargs.pop("rendering_mode", None)
                        factory_kwargs.pop("sleep_fn", None)
                        p_factory = pipeline_factory_creator(**factory_kwargs)
                else:
                    p_factory = make_four_pass_pipeline_factory(
                        llm=llm,
                        structural_failure_tracker=structural_failure_tracker,
                        no_cache=no_cache,
                        refresh_cache=refresh_cache,
                        provider_attempts=provider_attempts,
                        validation_attempts=validation_attempts,
                        provider=provider,
                        rendering_mode=rendering_mode,
                        sleep_fn=sleep_fn,
                        model_context_limit=model_context_limit,
                        model_output_limit=model_output_limit,
                    )

                if store_factory_creator is not None:
                    s_factory = store_factory_creator(output)
                else:
                    s_factory = make_four_pass_store_factory(output)

                runner = BenchmarkIngestionRunner(
                    pipeline_factory=p_factory,
                    store_factory=s_factory,
                    interaction_renderer=interaction_renderer,
                    config=BenchmarkIngestionConfig(
                        resume=True,
                        candidate_free_tag="system/no_memory_worthy_content",
                    ),
                    cancel_event=structural_failure_tracker.fatal_event,
                    progress_reporter=progress_reporter,
                    log_fn=log_fn,
                )

                if manifest_validator is not None:
                    manifest_validator(
                        case_dir=case_dir,
                        case_id=case.case_id,
                        rendering_mode=rendering_mode,
                        resume=True,
                        prompt_hashes=resolved_prompt_hashes,
                        provider=provider,
                        model=model,
                        model_context_limit=model_context_limit,
                        model_output_limit=model_output_limit,
                    )
                if not (case_dir / "ingestion_manifest.json").exists():
                    validate_and_write_four_pass_manifest(
                        benchmark=benchmark_name,
                        case_dir=case_dir,
                        case_id=case.case_id,
                        rendering_mode=rendering_mode,
                        input_modality=input_modality,
                        resume=True,
                        prompt_hashes=resolved_prompt_hashes,
                        provider=provider,
                        model=model,
                        note_identity_version=note_identity_version,
                        model_context_limit=model_context_limit,
                        model_output_limit=model_output_limit,
                    )

                result = runner.ingest_case(case, output_dir=case_dir)
                tags, _ = collect_note_tags(case_dir)

                with global_metrics_lock:
                    add_ingestion_metrics(metrics, result.metrics)

                result.metrics["ontology_size"] = len(tags)
                return result

            retry_config = CaseRetryConfig(
                max_attempts=case_attempts,
            )
            return run_case_with_retry(
                operation,
                case_id=case.case_id,
                config=retry_config,
                is_transient_fn=is_transient_exception,
                on_retry=on_retry,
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
            fatal=is_fatal_ingestion_exception(error),
            include_traceback=not concurrent,
        )
        output.case_settled(case_id=case.case_id, succeeded=False)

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
        actual_deferred = deferred_runner or run_cases_until_complete
        outcome = actual_deferred(
            cases_to_run,
            retry_config=deferred_retry_config,
            retry_state_path=base_out_dir / "_deferred_retry_state.json",
            output=output,
            **execution_options,
        )
    else:
        actual_concurrent = concurrent_runner or run_cases_concurrently
        outcome = actual_concurrent(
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
