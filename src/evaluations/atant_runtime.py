import json
import sys
from dataclasses import replace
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
from src.evaluations.ingestion.retry import CaseRetryConfig, run_case_with_retry, is_transient_exception
from src.methods.tag_graph.ingestion.circuit_breaker import StructuralFailureTracker

class AtantProgressReporter(IngestionProgressReporter):
    """Translates generic progress events into ATANT dashboard and log updates."""

    def __init__(
        self,
        case_idx: Optional[int],
        total_cases: Optional[int],
        worker_id: Optional[int],
        dashboard_lock,
        worker_statuses,
        draw_dashboard,
        log_fn: Callable[[str], None],
    ):
        self.case_idx = case_idx
        self.total_cases = total_cases
        self.worker_id = worker_id
        self.dashboard_lock = dashboard_lock
        self.worker_statuses = worker_statuses
        self.draw_dashboard = draw_dashboard
        self.log_fn = log_fn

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
            with self.dashboard_lock:
                self.worker_statuses[self.worker_id] = (
                    f"[{self.case_idx}/{self.total_cases}] Story {self.current_case_id} - {status_msg}"
                )
                self.draw_dashboard()

    def case_started(self, case: BenchmarkCase) -> None:
        self.current_case_id = case.case_id
        self.total_interactions = len(case.interactions)
        self.current_interaction_index = -1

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
        
        # Display the start of the batch
        sys.stdout.write(f"  [{self.current_batch_num}/{total}] Batch {self.current_batch_num} ({self.current_batch_time}): ")
        sys.stdout.flush()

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
        if result.skipped_existing:
            sys.stdout.write(". (cached)")
        else:
            u_stat = result.stage_status.get("user_concepts", "complete")
            a_stat = "skip"
            m_stat = result.stage_status.get("mapping", "complete")
            p_stat = result.stage_status.get("pruning", "complete")
            sys.stdout.write(f"User={u_stat} Assist={a_stat} Map={m_stat} Prune={p_stat}")
            
        sys.stdout.write(" saved.\n")
        sys.stdout.flush()
        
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
    provider_attempts: int = 6,
    validation_attempts: int = 3,
    provider: Optional[str] = None,
    sleep_fn: Optional[Callable[[float], None]] = None,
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
        pipeline_version="four_pass_hierarchical_v1",
        rendering_mode="default",
        sleep_fn=sleep_fn,
    )


def make_atant_store_factory() -> Callable[[Path], FileTagGraphStore]:
    """Create an ATANT TagGraph store factory."""
    return lambda case_dir: FileTagGraphStore(case_dir)


def validate_and_write_manifest(
    case_dir: Path,
    case_id: str,
    ingestion_mode: str,
    prompt_hashes: dict,
    resume: bool,
    provider: Optional[str] = None,
    model: Optional[str] = None,
) -> None:
    """Validate output directory manifest for resume protection, and write it."""
    manifest_path = case_dir / "ingestion_manifest.json"
    
    # Check for existing notes
    has_notes = len(list(case_dir.glob("*.md"))) > 0
    
    config_data = {
        "provider": provider,
        "model": model,
        "rendering_mode": "default",
        "prompt_hashes": prompt_hashes if ingestion_mode == "four-pass" else {},
        "note_identity_version": "compact_v0",
    }
    from src.evaluations.ingestion.manifest import compute_config_fingerprint
    expected_fingerprint = compute_config_fingerprint(config_data)

    if has_notes:
        if not manifest_path.exists():
            if ingestion_mode != "legacy" and resume:
                raise ValueError(f"Resume rejected: case {case_id} has legacy notes but requested {ingestion_mode} ingestion.")
            existing_mode = "legacy"
        else:
            try:
                from src.evaluations.ingestion.manifest import read_ingestion_manifest, validate_manifest_for_resume
                manifest = read_ingestion_manifest(manifest_path)
                if resume:
                    validate_manifest_for_resume(
                        manifest,
                        expected_benchmark="atant",
                        expected_mode=ingestion_mode,
                        expected_case_id=case_id,
                        expected_provider=provider,
                        expected_model=model if ingestion_mode == "four-pass" else None,
                        expected_pipeline_version="four_pass_hierarchical_v1" if ingestion_mode == "four-pass" else "legacy",
                        expected_hashes=prompt_hashes if ingestion_mode == "four-pass" else None,
                        expected_config_fingerprint=expected_fingerprint,
                        expected_note_identity_version="compact_v0",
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
                    p.unlink(missing_ok=True)
                manifest_path.unlink(missing_ok=True)

    if ingestion_mode == "four-pass":
        from src.evaluations.ingestion.manifest import IngestionManifest, write_ingestion_manifest
        manifest = IngestionManifest(
            manifest_version=1,
            benchmark="atant",
            case_id=case_id,
            ingestion_mode=ingestion_mode,
            rendering_mode="default",
            input_modality="text",
            pipeline_version="four_pass_hierarchical_v1",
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


import threading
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

dashboard_lock = threading.RLock()
global_metrics_lock = threading.Lock()
GLOBAL_METRICS = {}
worker_statuses = []
total_cases_count = 0
total_completed = 0
total_failed = 0
first_draw = True
dashboard_enabled = False


def draw_dashboard():
    global first_draw
    with dashboard_lock:
        if not dashboard_enabled:
            return
        if first_draw:
            sys.stdout.write("\n" * (len(worker_statuses) + 2))
            sys.stdout.flush()
            first_draw = False

        sys.stdout.write(f"\033[{len(worker_statuses) + 2}A")
        sys.stdout.write("=" * 70 + "\n")
        sys.stdout.write(f"ATANT Ingestion Workers Status ({total_completed}/{total_cases_count} cases done):\n")
        for i, status in enumerate(worker_statuses):
            sys.stdout.write(f"  Worker {i}: {status}\n")
        sys.stdout.write("=" * 70 + "\n")
        sys.stdout.flush()


def run_atant_four_pass_ingestion(
    *,
    cases_to_run: Sequence[BenchmarkCase],
    base_out_dir: Path,
    create_llm_for_worker: Callable[[int], Any],
    provider: str,
    workers: int,
    no_cache: bool = False,
    refresh_cache: bool = False,
    provider_attempts: int = 3,
    validation_attempts: int = 3,
    case_attempts: int = 3,
    retry_failed_cases_until_complete: bool = False,
    deferred_retry_config: DeferredRetryConfig | None = None,
) -> CaseRunSummary:
    """Orchestrates case-level concurrency and retries for ATANT four-pass ingestion."""
    global total_cases_count, worker_statuses, total_completed, total_failed, first_draw, dashboard_enabled, GLOBAL_METRICS
    total_cases_count = len(cases_to_run)
    worker_statuses = ["Idle"] * workers
    total_completed = 0
    total_failed = 0
    first_draw = True
    dashboard_enabled = workers > 1 and sys.stdout.isatty()
    GLOBAL_METRICS = {}

    structural_failure_tracker = StructuralFailureTracker(
        failure_limit=8,
        abort_on_threshold=not retry_failed_cases_until_complete,
    )
    adapter = AtantAdapter()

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
                if workers == 1:
                    print(msg, flush=True)

            def on_retry(num, exc, wait_sec):
                if workers > 1:
                    with dashboard_lock:
                        worker_statuses[worker_id] = (
                            f"[{case_idx}/{total}] {case.case_id} - provider failure; case retry {num + 1}/{case_attempts}"
                        )
                        draw_dashboard()
                else:
                    print(f"[{case_idx}/{total}] {case.case_id} - provider failure; case retry {num + 1}/{case_attempts}. Waiting {wait_sec:.1f}s...", flush=True)

            def operation():
                progress_reporter = AtantProgressReporter(
                    case_idx=case_idx,
                    total_cases=total,
                    worker_id=worker_id,
                    dashboard_lock=dashboard_lock,
                    worker_statuses=worker_statuses,
                    draw_dashboard=draw_dashboard,
                    log_fn=log_fn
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
                    ),
                    store_factory=make_atant_store_factory(),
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
                expected_model = getattr(llm, "model_name", getattr(llm, "model", "unknown"))
                validate_and_write_manifest(
                    case_dir=case_dir,
                    case_id=case.case_id,
                    ingestion_mode="four-pass",
                    prompt_hashes=prompt_hashes,
                    resume=True,
                    provider=provider,
                    model=expected_model,
                )

                result = runner.ingest_case(case, output_dir=case_dir)
                from src.evaluations.ingestion.diagnostics import collect_note_tags
                tags, _ = collect_note_tags(case_dir)
                
                with global_metrics_lock:
                    add_ingestion_metrics(GLOBAL_METRICS, result.metrics)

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

    print(f"Processing {total_cases_count} cases with {workers} worker(s)...")

    def on_case_success(_case, result, completed, concurrent):
        global total_completed, first_draw
        total_completed += 1
        if not concurrent:
            return
        with dashboard_lock:
            if not dashboard_enabled:
                print(
                    f"[{completed}/{total_cases_count}] done  {result.case_id}  "
                    f"({result.processed_count} turns, "
                    f"{result.metrics.get('ontology_size', 0)} tags)",
                    flush=True,
                )
            else:
                erase_count = workers + 2
                sys.stdout.write(f"\033[{erase_count}A")
                for _ in range(erase_count):
                    sys.stdout.write("\r\033[K\n")
                sys.stdout.write(f"\033[{erase_count}A")
                sys.stdout.write(
                    f"[{completed}/{total_cases_count}] done  {result.case_id}  "
                    f"({result.processed_count} turns, "
                    f"{result.metrics.get('ontology_size', 0)} tags)\n"
                )
                sys.stdout.flush()
                first_draw = True
                draw_dashboard()

    def on_case_failure(case, error, _completed, concurrent):
        global total_failed
        with dashboard_lock:
            total_failed += 1
        if concurrent:
            label = (
                "FATAL RUN ERROR"
                if is_fatal_ingestion_exception(error)
                else "CASE FAILED"
            )
            print(f"\n[{label}] Worker failed case {case.case_id}: {error}")
        else:
            import traceback

            print("\n[CASE FAILED] Traceback:")
            traceback.print_exc()
            print(f"[CASE FAILED] {case.case_id}: {error}")

    execution_options = {
        "run_case": process_one_case_with_retries,
        "max_workers": workers,
        "metrics": GLOBAL_METRICS,
        "on_concurrent_start": draw_dashboard,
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
            **execution_options,
        )
    else:
        outcome = run_cases_concurrently(
            cases_to_run,
            **execution_options,
        )
    final_metrics = {
        **outcome.summary.metrics,
        "structural_failures_total": structural_failure_tracker.total_failures,
        "structural_failures_by_stage": (
            structural_failure_tracker.failures_by_stage
        ),
    }
    return replace(outcome.summary, metrics=final_metrics)
