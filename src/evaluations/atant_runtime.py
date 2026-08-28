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


def validate_and_write_atant_manifest(
    case_dir: Path,
    case_id: str,
    rendering_mode: str = "default",
    resume: bool = True,
    prompt_hashes: dict | None = None,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    *,
    model_context_limit: int,
    model_output_limit: int,
) -> None:
    validate_and_write_manifest(
        case_dir=case_dir,
        case_id=case_id,
        ingestion_mode="four-pass",
        prompt_hashes=prompt_hashes or get_four_pass_hashes(),
        resume=resume,
        provider=provider,
        model=model,
        model_context_limit=model_context_limit,
        model_output_limit=model_output_limit,
    )


from src.evaluations.ingestion.four_pass_runtime import (
    FourPassBenchmarkPolicy,
    run_four_pass_ingestion,
)


def make_atant_four_pass_policy() -> FourPassBenchmarkPolicy:
    """Create benchmark policy for ATANT four-pass ingestion."""
    return FourPassBenchmarkPolicy(
        benchmark="atant",
        adapter=AtantAdapter(),
        progress_reporter_factory=AtantProgressReporter,
        input_modality="text",
        rendering_mode="default",
        note_identity_version="compact_v0",
        pipeline_factory_creator=make_atant_pipeline_factory,
        store_factory_creator=make_atant_store_factory,
        manifest_validator=validate_and_write_atant_manifest,
        prompt_hashes_fn=get_four_pass_hashes,
    )


def run_atant_four_pass_ingestion(
    *,
    context: Optional[Any] = None,
    cases_to_run: Optional[Sequence[BenchmarkCase]] = None,
    base_out_dir: Optional[Path] = None,
    create_llm_for_worker: Optional[Callable[[int], Any]] = None,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    workers: Optional[int] = None,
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
    """Orchestrates case-level concurrency and retries for ATANT four-pass ingestion.

    Delegates execution to shared four_pass_runtime with fail_fast=False and
    is_fatal_exception=is_fatal_ingestion_exception.
    """
    if context is None and (model is None or not str(model).strip()):
        raise ValueError("model is required")

    policy = make_atant_four_pass_policy()

    return run_four_pass_ingestion(
        context=context,
        policy=policy,
        cases_to_run=cases_to_run,
        base_out_dir=base_out_dir,
        create_llm_for_worker=create_llm_for_worker,
        provider=provider,
        model=model,
        workers=workers,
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
