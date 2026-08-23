import json
import threading
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence, List

from src.evaluations.benchmarking.contracts import (
    BenchmarkCase,
    BenchmarkInteraction,
    InteractionIngestionResult,
    IngestionCaseResult,
)
from src.evaluations.ingestion.protocols import IngestionProgressReporter
from src.evaluations.ingestion.runner import (
    BenchmarkIngestionRunner,
    BenchmarkIngestionConfig,
)
from src.evaluations.ingestion.taggraph_store import FileTagGraphStore
from src.evaluations.ingestion.pipeline_factory import create_case_ingestion_pipeline
from src.methods.tag_graph.ingestion.contracts import FOUR_PASS_PIPELINE_VERSION
from src.evaluations.ingestion.retry import CaseRetryConfig, run_case_with_retry, is_transient_exception
from src.methods.tag_graph.ingestion.circuit_breaker import StructuralFailureTracker
from src.evaluations.ingestion.metrics import add_ingestion_metrics
from src.evaluations.ingestion.output import (
    IngestionOutput,
    NullIngestionOutput,
)

class AtantProgressReporter(IngestionProgressReporter):
    """Translates generic progress events into ATANT dashboard and log updates."""

    def __init__(
        self,
        case_idx: Optional[int],
        total_cases: Optional[int],
        worker_id: Optional[int],
        log_fn: Callable[[str], None],
        output: IngestionOutput | None = None,
    ):
        self.case_idx = case_idx
        self.total_cases = total_cases
        self.worker_id = worker_id
        self.log_fn = log_fn
        self.output = output or NullIngestionOutput()

        # Runtime state
        self.current_case_id = ""
        self.stage_stats = {
            "user_concepts": "pending",
            "assistant_concepts": "skip",
            "mapping": "pending",
            "pruning": "pending",
        }
        self.current_interaction_index = -1
        self.total_interactions = 0
        self.current_batch_num = 0
        self.current_batch_time = ""

    def _update_status(self, status_msg: str):
        if self.case_idx is not None and self.worker_id is not None:
            message = (
                f"[{self.case_idx}/{self.total_cases}] Story "
                f"{self.current_case_id} - {status_msg}"
            )
            self.output.worker_status(self.worker_id, message)

    def case_started(self, case: BenchmarkCase) -> None:
        self.current_case_id = case.case_id
        self.total_interactions = len(case.interactions)
        self.current_interaction_index = -1
        self.output.case_started(case_id=case.case_id)

        category = case.metadata.get("stress_category", "unknown")
        story_name = case.metadata.get("story_name", "")
        
        start_msg = (
            f"\n--- Story {self.case_idx}/{self.total_cases}: {case.case_id} {story_name} ({category}) ---"
            if (self.case_idx is not None and self.total_cases is not None)
            else f"\n--- Story: {case.case_id} {story_name} ({category}) ---"
        )
        self.log_fn(start_msg)
        self._update_status("Starting...")

    def interaction_started(
        self,
        case: BenchmarkCase,
        interaction: BenchmarkInteraction,
        index: int,
        total: int,
    ) -> None:
        self.current_interaction_index = index
        self.current_batch_num = interaction.metadata.get("batch_index", 0) + 1
        self.current_batch_time = interaction.metadata.get("raw_time", "Unknown Time")
        
        self.log_fn(
            f"  [{self.current_batch_num}/{total}] Batch "
            f"{self.current_batch_num} ({self.current_batch_time})"
        )

        self._update_status(
            f"B{self.current_batch_num}/{total}: checking/skipping existing notes"
        )
        self.stage_stats = {
            "user_concepts": "pending",
            "assistant_concepts": "skip",
            "mapping": "pending",
            "pruning": "pending",
        }

    def stage_status(
        self,
        interaction_id: str,
        stage: str,
        status: str,
    ) -> None:
        self.stage_stats[stage] = status
        u_stat = self.stage_stats["user_concepts"]
        a_stat = self.stage_stats["assistant_concepts"]
        m_stat = self.stage_stats["mapping"]
        p_stat = self.stage_stats["pruning"]
        self._update_status(
            f"B{self.current_batch_num}/{self.total_interactions}: User={u_stat} Assist={a_stat} Map={m_stat} Prune={p_stat}"
        )

    def interaction_completed(
        self,
        result: InteractionIngestionResult,
    ) -> None:
        self.output.turn_completed(
            case_id=self.current_case_id,
            interaction_id=result.interaction_id,
        )
        if result.skipped_existing:
            status_line = ". (cached) saved."
        else:
            u_stat = result.stage_status.get("user_concepts", "complete")
            a_stat = "skip"
            m_stat = result.stage_status.get("mapping", "complete")
            p_stat = result.stage_status.get("pruning", "complete")
            status_line = (
                f"User={u_stat} Assist={a_stat} Map={m_stat} "
                f"Prune={p_stat} saved."
            )
        self.log_fn(status_line)
        
        self._update_status(
            f"B{self.current_batch_num}/{self.total_interactions} completed"
        )

    def case_completed(self, result: IngestionCaseResult) -> None:
        pass


def make_atant_pipeline_factory(
    llm,
    structural_failure_tracker,
    no_cache: bool = False,
    refresh_cache: bool = False,
    provider_attempts: int = 3,
    validation_attempts: int = 3,
    provider: Optional[str] = None,
    sleep_fn: Optional[Callable[[float], None]] = None,
    *,
    model_context_limit: int,
    model_output_limit: int,
) -> Callable[[Path, Callable[[str], None]], Any]:
    """Create an ATANT case pipeline factory closure."""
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
        rendering_mode="default",
        sleep_fn=sleep_fn,
        model_context_limit=model_context_limit,
        model_output_limit=model_output_limit,
    )


def make_atant_store_factory(
    output: IngestionOutput | None = None,
) -> Callable[[Path], FileTagGraphStore]:
    """Create an ATANT TagGraph store factory."""
    return lambda case_dir: FileTagGraphStore(case_dir, output=output)


def validate_and_write_manifest(
    case_dir: Path,
    case_id: str,
    ingestion_mode: str,
    prompt_hashes: dict,
    resume: bool,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    model_context_limit: Optional[int] = None,
    model_output_limit: Optional[int] = None,
) -> None:
    """Validate output directory manifest for resume protection, and write it."""
    if ingestion_mode == "four-pass":
        for field_name, value in [("model_context_limit", model_context_limit), ("model_output_limit", model_output_limit)]:
            if type(value) is not int:
                raise TypeError(f"validate_and_write_manifest requires int for {field_name} in four-pass mode, got {type(value).__name__}")
            if value <= 0:
                raise ValueError(f"validate_and_write_manifest requires positive integer for {field_name} in four-pass mode, got {value}")

    manifest_path = case_dir / "ingestion_manifest.json"
    
    # Check for existing notes
    has_notes = len([p for p in case_dir.glob("*.md") if p.is_file() and p.name != "ontology.md"]) > 0
    
    config_data = {
        "provider": provider,
        "model": model,
        "rendering_mode": "default",
        "prompt_hashes": prompt_hashes if ingestion_mode == "four-pass" else {},
        "note_identity_version": "compact_v0",
    }
    if ingestion_mode == "four-pass":
        config_data["model_context_limit"] = model_context_limit
        config_data["model_output_limit"] = model_output_limit
    from src.evaluations.ingestion.manifest import compute_config_fingerprint
    expected_fingerprint = compute_config_fingerprint(config_data)

    if has_notes:
        if not manifest_path.exists():
            if ingestion_mode != "legacy" and resume:
                raise ValueError(f"Resume rejected: case {case_id} has legacy notes but requested {ingestion_mode} ingestion.")
            existing_mode = "legacy"
        else:
            try:
                from src.evaluations.ingestion.manifest import (
                    compatible_extraction_prompt_hashes,
                    read_ingestion_manifest,
                    validate_manifest_for_resume,
                )
                manifest = read_ingestion_manifest(manifest_path)
                if resume:
                    validate_manifest_for_resume(
                        manifest,
                        expected_benchmark="atant",
                        expected_mode=ingestion_mode,
                        expected_case_id=case_id,
                        expected_provider=provider,
                        expected_model=model if ingestion_mode == "four-pass" else None,
                        expected_pipeline_version=FOUR_PASS_PIPELINE_VERSION if ingestion_mode == "four-pass" else "legacy",
                        expected_hashes=prompt_hashes if ingestion_mode == "four-pass" else None,
                        expected_config_fingerprint=expected_fingerprint,
                        expected_note_identity_version="compact_v0",
                        compatible_prompt_hashes=(
                            compatible_extraction_prompt_hashes()
                            if ingestion_mode == "four-pass"
                            else ()
                        ),
                    )
                existing_mode = manifest.ingestion_mode
            except Exception as e:
                if resume:
                    raise ValueError(f"Resume rejected: {e}")
                existing_mode = "incompatible"
                
        if existing_mode != ingestion_mode or existing_mode == "incompatible":
            if not resume:
                # If not resuming, clean out incompatible files
                for p in case_dir.glob("*.md"):
                    if p.is_file() and p.name != "ontology.md":
                        p.unlink(missing_ok=True)
                manifest_path.unlink(missing_ok=True)

    if ingestion_mode == "four-pass":
        from src.evaluations.ingestion.manifest import IngestionManifest, write_ingestion_manifest
        manifest = IngestionManifest(
            manifest_version=2,
            benchmark="atant",
            case_id=case_id,
            ingestion_mode=ingestion_mode,
            rendering_mode="default",
            input_modality="text",
            pipeline_version=FOUR_PASS_PIPELINE_VERSION,
            prompt_hashes=prompt_hashes,
            provider=provider,
            model=model,
            config_fingerprint=expected_fingerprint,
            note_identity_version="compact_v0",
        )
        case_dir.mkdir(parents=True, exist_ok=True)
        write_ingestion_manifest(manifest, manifest_path)


def get_four_pass_hashes() -> dict:
    """Compatibility name for the shared four-pass prompt fingerprint."""

    from src.evaluations.ingestion.manifest import extraction_prompt_hashes

    return extraction_prompt_hashes()


from src.evaluations.benchmarks.atant import AtantAdapter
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
from src.evaluations.ingestion.resume_progress import (
    build_resumable_work_plan,
)

global_metrics_lock = threading.Lock()


def run_atant_four_pass_ingestion(
    *,
    cases_to_run: Sequence[BenchmarkCase],
    base_out_dir: Path,
    create_llm_for_worker: Callable[[int], Any],
    provider: str,
    model: str,
    workers: int,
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
    """Orchestrates case-level concurrency and retries for ATANT four-pass ingestion."""
    output = output or NullIngestionOutput()
    total_cases_count = len(cases_to_run)
    metrics: dict = {}
    adapter = AtantAdapter()

    from src.evaluations.ingestion.decision_audit import validate_sidecars_for_resume
    from src.evaluations.ingestion.manifest import preflight_all_cases_for_resume

    preflight_all_cases_for_resume(
        cases_to_run,
        base_out_dir,
        adapter,
        provider=provider,
        model=model,
        rendering_mode="default",
        input_modality="text",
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
        benchmark="atant",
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
    def process_one_case_with_retries(case, case_idx, total, worker_id=None):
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
                progress_reporter = AtantProgressReporter(
                    case_idx=case_idx,
                    total_cases=total,
                    worker_id=worker_id,
                    log_fn=log_fn,
                    output=output,
                )
                runner = BenchmarkIngestionRunner(
                    pipeline_factory=make_atant_pipeline_factory(
                        llm=llm,
                        structural_failure_tracker=structural_failure_tracker,
                        no_cache=no_cache,
                        refresh_cache=refresh_cache,
                        provider_attempts=provider_attempts,
                        validation_attempts=validation_attempts,
                        provider=provider,
                        model_context_limit=model_context_limit,
                        model_output_limit=model_output_limit,
                    ),
                    store_factory=make_atant_store_factory(output),
                    config=BenchmarkIngestionConfig(
                        resume=True,
                        candidate_free_tag="system/no_memory_worthy_content"
                    ),
                    cancel_event=structural_failure_tracker.fatal_event,
                    progress_reporter=progress_reporter,
                    log_fn=log_fn
                )

                # Manifest protection
                prompt_hashes = get_four_pass_hashes()
                validate_and_write_manifest(
                    case_dir=case_dir,
                    case_id=case.case_id,
                    ingestion_mode="four-pass",
                    prompt_hashes=prompt_hashes,
                    resume=True,
                    provider=provider,
                    model=model,
                    model_context_limit=model_context_limit,
                    model_output_limit=model_output_limit,
                )

                result = runner.ingest_case(case, output_dir=case_dir)
                from src.evaluations.ingestion.diagnostics import collect_note_tags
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
        "sequential_failure_message": "Ingestion aborted: {error}",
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
