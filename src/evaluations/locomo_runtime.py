import json
import sys
import queue
import time
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from src.evaluations.benchmarking.contracts import (
    BenchmarkCase,
    BenchmarkInteraction,
    InteractionIngestionResult,
    IngestionCaseResult,
)
from src.evaluations.benchmarking.ingestion_protocols import IngestionProgressReporter
from src.evaluations.benchmarking.ingestion_runner import (
    BenchmarkIngestionRunner,
    BenchmarkIngestionConfig,
)
from src.evaluations.benchmarking.taggraph_store import FileTagGraphStore
from src.evaluations.longmemeval_ingestion import create_case_ingestion_pipeline
from src.evaluations.benchmarking.diagnostics import analyze_case_directory
from src.evaluations.benchmarking.metrics_aggregation import add_ingestion_metrics
from src.evaluations.benchmarking.case_retry import CaseRetryConfig, run_case_with_retry
from src.evaluations.benchmarking.runtime_contracts import CaseRunSummary
from src.evaluations.benchmarking.locomo_rendering import LocomoInteractionRenderer
from src.methods.tag_graph.ingestion.circuit_breaker import StructuralFailureTracker


class LocomoProgressReporter(IngestionProgressReporter):
    """Translates generic progress events into LoCoMo dashboard and log updates."""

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
            "assistant_concepts": "skip",  # Always skip assistant for user-only turns
            "mapping": "pending",
            "pruning": "pending",
        }
        self.current_interaction_index = -1
        self.total_interactions = 0
        self.current_speaker = ""
        self.current_session_id = ""

    def _update_status(self, status_msg: str):
        if self.case_idx is not None and self.worker_id is not None:
            with self.dashboard_lock:
                self.worker_statuses[self.worker_id] = (
                    f"[{self.case_idx}/{self.total_cases}] {self.current_case_id} - {status_msg}"
                )
                self.draw_dashboard()

    def case_started(self, case: BenchmarkCase) -> None:
        self.current_case_id = case.case_id
        self.total_interactions = len(case.interactions)
        start_prefix = (
            f"[{self.case_idx}/{self.total_cases}] Starting LoCoMo Case {case.case_id}..."
            if (self.case_idx is not None and self.total_cases is not None)
            else f"[{case.case_id}] Starting LoCoMo Case..."
        )
        self.log_fn(start_prefix)
        self._update_status("Starting...")

    def interaction_started(
        self,
        case: BenchmarkCase,
        interaction: BenchmarkInteraction,
        index: int,
        total: int,
    ) -> None:
        self.current_interaction_index = index
        self.current_speaker = interaction.metadata.get("speaker", "Unknown")
        self.current_session_id = interaction.session_id or ""

        self._update_status(
            f"Turn {index+1}/{total} (Session {self.current_session_id}): checking cache/resuming"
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
        if stage == "assistant_concepts":
            self.stage_stats[stage] = "skip"
        else:
            self.stage_stats[stage] = status

        u_stat = self.stage_stats["user_concepts"]
        m_stat = self.stage_stats["mapping"]
        p_stat = self.stage_stats["pruning"]
        self._update_status(
            f"Turn {self.current_interaction_index+1}/{self.total_interactions} ({self.current_speaker}): User={u_stat} Assist=skip Map={m_stat} Prune={p_stat}"
        )

    def interaction_completed(
        self,
        result: InteractionIngestionResult,
    ) -> None:
        if result.skipped_existing:
            sys.stdout.write(".")
            sys.stdout.flush()
        else:
            u_stat = result.stage_status.get("user_concepts", "complete")
            m_stat = result.stage_status.get("mapping", "complete")
            p_stat = result.stage_status.get("pruning", "complete")
            prefix = (
                f"[{self.case_idx}/{self.total_cases} {self.current_case_id}]"
                if (self.case_idx is not None and self.total_cases is not None)
                else f"[{self.current_case_id}]"
            )
            self.log_fn(
                f"{prefix} Turn {self.current_interaction_index+1}/{self.total_interactions} ({self.current_speaker}): User={u_stat} Assist=skip Map={m_stat} Prune={p_stat}"
            )
            self._update_status(
                f"Turn {self.current_interaction_index+1}/{self.total_interactions} ({self.current_speaker}): User={u_stat} Assist=skip Map={m_stat} Prune={p_stat}"
            )

    def case_completed(self, result: IngestionCaseResult) -> None:
        pass


def make_locomo_pipeline_factory(
    llm,
    structural_failure_tracker,
    no_cache: bool = False,
    refresh_cache: bool = False,
    provider_attempts: int = 6,
    validation_attempts: int = 3,
    provider: Optional[str] = None,
    rendering_mode: Optional[str] = "speaker_caption",
    sleep_fn: Optional[Callable[[float], None]] = None,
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
        pipeline_version="four_pass_hierarchical_v1",
        rendering_mode=rendering_mode,
        sleep_fn=sleep_fn,
    )


def make_locomo_store_factory() -> Callable[[Path], FileTagGraphStore]:
    """Create a TagGraph store factory."""
    return lambda case_dir: FileTagGraphStore(case_dir)


def get_locomo_four_pass_hashes() -> dict:
    """Compute prompt hashes for manifest validation."""
    import hashlib
    from src.methods.tag_graph.prompts import (
        USER_CONCEPT_PROMPT,
        CONCEPT_MAPPING_PROMPT,
        PRUNING_PROMPT,
    )
    return {
        "user": hashlib.sha256(USER_CONCEPT_PROMPT.encode("utf-8")).hexdigest()[:16],
        "mapping": hashlib.sha256(CONCEPT_MAPPING_PROMPT.encode("utf-8")).hexdigest()[:16],
        "pruning": hashlib.sha256(PRUNING_PROMPT.encode("utf-8")).hexdigest()[:16],
    }


def validate_and_write_locomo_manifest(
    case_dir: Path,
    case_id: str,
    rendering_mode: str,
    resume: bool,
    prompt_hashes: dict,
    provider: Optional[str] = None,
    model: Optional[str] = None,
) -> None:
    """Validate manifest details for resume protections, and update them."""
    manifest_path = case_dir / "ingestion_manifest.json"
    has_notes = len(list(case_dir.glob("*.md"))) > 0

    expected_modality = "caption-augmented-text" if rendering_mode == "speaker_caption" else "text"

    config_data = {
        "provider": provider,
        "model": model,
        "rendering_mode": rendering_mode,
        "prompt_hashes": prompt_hashes,
        "note_identity_version": "compact_v0",
    }
    from src.evaluations.benchmarking.manifest import compute_config_fingerprint, read_ingestion_manifest, validate_manifest_for_resume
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
                        expected_pipeline_version="four_pass_hierarchical_v1",
                        expected_hashes=prompt_hashes,
                        expected_config_fingerprint=expected_fingerprint,
                        expected_note_identity_version="compact_v0",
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
                    p.unlink(missing_ok=True)
                manifest_path.unlink(missing_ok=True)


class FatalRunError(Exception):
    pass


# Global tracking for concurrent drawing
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
        sys.stdout.write(f"LoCoMo Ingestion Workers Status ({total_completed}/{total_cases_count} cases done):\n")
        for i, status in enumerate(worker_statuses):
            sys.stdout.write(f"  Worker {i}: {status}\n")
        sys.stdout.write("=" * 70 + "\n")
        sys.stdout.flush()


def run_locomo_ingestion(
    *,
    cases_to_run: Sequence[BenchmarkCase],
    base_out_dir: Path,
    llm: Any,
    provider: str,
    workers: int,
    rendering_mode: str,
    no_cache: bool = False,
    refresh_cache: bool = False,
    provider_attempts: int = 3,
    validation_attempts: int = 3,
    case_attempts: int = 3,
) -> CaseRunSummary:
    """Orchestrates sequential or concurrent LoCoMo cases ingestion."""
    global total_cases_count, worker_statuses, total_completed, total_failed, first_draw, dashboard_enabled, GLOBAL_METRICS
    total_cases_count = len(cases_to_run)
    worker_statuses = ["Idle"] * workers
    total_completed = 0
    total_failed = 0
    first_draw = True
    dashboard_enabled = workers > 1 and sys.stdout.isatty()
    GLOBAL_METRICS = {}

    structural_failure_tracker = StructuralFailureTracker(failure_limit=8)
    renderer = LocomoInteractionRenderer(mode=rendering_mode)

    def process_one_case_with_retries(case, case_idx, total, worker_id=None):
        from src.evaluations.benchmarks.locomo import LocomoAdapter
        adapter = LocomoAdapter()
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
        )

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
                progress_reporter = LocomoProgressReporter(
                    case_idx=case_idx,
                    total_cases=total,
                    worker_id=worker_id,
                    dashboard_lock=dashboard_lock,
                    worker_statuses=worker_statuses,
                    draw_dashboard=draw_dashboard,
                    log_fn=log_fn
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
                    ),
                    store_factory=make_locomo_store_factory(),
                    interaction_renderer=renderer,
                    config=BenchmarkIngestionConfig(
                        resume=True,
                        candidate_free_tag="system/no_memory_worthy_content"
                    ),
                    progress_reporter=progress_reporter,
                    log_fn=log_fn
                )

                from src.evaluations.benchmarking.manifest import IngestionManifest, write_ingestion_manifest, compute_config_fingerprint
                config_data = {
                    "provider": provider,
                    "model": getattr(llm, "model_name", getattr(llm, "model", "unknown")),
                    "rendering_mode": rendering_mode,
                    "prompt_hashes": get_locomo_four_pass_hashes(),
                    "note_identity_version": "compact_v0",
                }
                config_fingerprint = compute_config_fingerprint(config_data)

                manifest = IngestionManifest(
                    manifest_version=1,
                    benchmark="locomo",
                    case_id=case.case_id,
                    ingestion_mode="four-pass",
                    rendering_mode=rendering_mode,
                    input_modality="caption-augmented-text" if rendering_mode == "speaker_caption" else "text",
                    pipeline_version="four_pass_hierarchical_v1",
                    prompt_hashes=get_locomo_four_pass_hashes(),
                    provider=provider,
                    model=getattr(llm, "model_name", getattr(llm, "model", "unknown")),
                    config_fingerprint=config_fingerprint,
                    note_identity_version="compact_v0",
                )
                write_ingestion_manifest(manifest, case_dir / "ingestion_manifest.json")

                result = runner.ingest_case(case, output_dir=case_dir)
                from src.evaluations.benchmarking.diagnostics import collect_note_tags
                tags, _ = collect_note_tags(case_dir)
                
                with global_metrics_lock:
                    add_ingestion_metrics(GLOBAL_METRICS, result.metrics)

                result.metrics["ontology_size"] = len(tags)
                return result

            from src.evaluations.benchmarking.case_retry import is_transient_exception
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

    successful_results = []

    if workers == 1:
        for idx, case in enumerate(cases_to_run, start=1):
            try:
                res = process_one_case_with_retries(case, idx, total_cases_count)
                successful_results.append(res)
                total_completed += 1
            except Exception as e:
                total_failed += 1
                import traceback
                print("\n[CASE FAILED] Traceback:")
                traceback.print_exc()
                print(f"[CASE FAILED] {case.case_id}: {e}")
                raise FatalRunError(f"Ingestion aborted due to case failure: {e}")
    else:
        from concurrent.futures import ThreadPoolExecutor, as_completed
        worker_id_queue = queue.Queue()
        for i in range(workers):
            worker_id_queue.put(i)

        def worker_wrapper(case, idx, total):
            w_id = worker_id_queue.get()
            try:
                return process_one_case_with_retries(case, idx, total, w_id)
            finally:
                worker_id_queue.put(w_id)

        draw_dashboard()

        done = 0
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futures = {
                ex.submit(worker_wrapper, case, idx, total_cases_count): case
                for idx, case in enumerate(cases_to_run, start=1)
            }
            try:
                for fut in as_completed(futures):
                    case = futures[fut]
                    done += 1
                    try:
                        r = fut.result()
                        successful_results.append(r)
                        with dashboard_lock:
                            total_completed += 1
                            if not dashboard_enabled:
                                print(f"[{done}/{total_cases_count}] done  {r.case_id}  "
                                      f"({r.processed_count} turns, {r.metrics.get('ontology_size', 0)} tags)", flush=True)
                            else:
                                erase_count = workers + 2
                                sys.stdout.write(f"\033[{erase_count}A")
                                for _ in range(erase_count):
                                    sys.stdout.write("\r\033[K\n")
                                sys.stdout.write(f"\033[{erase_count}A")
                                sys.stdout.write(f"[{done}/{total_cases_count}] done  {r.case_id}  "
                                                 f"({r.processed_count} turns, {r.metrics.get('ontology_size', 0)} tags)\n")
                                sys.stdout.flush()
                                first_draw = True
                                draw_dashboard()

                    except Exception as e:
                        with dashboard_lock:
                            total_failed += 1
                        print(f"\n[FATAL RUN ERROR] Worker failed case {case.case_id}: {e}")
                        for f in futures:
                            f.cancel()
                        raise FatalRunError(f"Worker failure: {e}")
            finally:
                ex.shutdown(wait=False)

    return CaseRunSummary(
        total_cases=len(cases_to_run),
        succeeded_cases=total_completed,
        failed_cases=total_failed,
        skipped_interactions=sum(r.skipped_count for r in successful_results),
        processed_interactions=sum(r.processed_count for r in successful_results),
        metrics=GLOBAL_METRICS
    )
