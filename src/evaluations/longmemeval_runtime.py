import sys
import queue
import time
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
from src.evaluations.benchmarks.longmemeval import LongMemEvalAdapter
from src.evaluations.ingestion.diagnostics import analyze_case_directory
from src.evaluations.ingestion.metrics import add_ingestion_metrics
from src.evaluations.ingestion.retry import CaseRetryConfig, run_case_with_retry, is_transient_exception
from src.evaluations.benchmarking.runtime_contracts import CaseRunSummary
from src.methods.tag_graph.ingestion.circuit_breaker import StructuralFailureTracker


class LongMemEvalProgressReporter(IngestionProgressReporter):
    """Translates generic progress events into LongMemEval dashboard and log updates."""

    def __init__(
        self,
        case_idx: Optional[int],
        total_cases: Optional[int],
        worker_id: Optional[int],
        dashboard_lock,
        worker_statuses,
        draw_dashboard,
        log_fn: Callable[[str], None],
        total_sessions: int,
    ):
        self.case_idx = case_idx
        self.total_cases = total_cases
        self.worker_id = worker_id
        self.dashboard_lock = dashboard_lock
        self.worker_statuses = worker_statuses
        self.draw_dashboard = draw_dashboard
        self.log_fn = log_fn
        self.total_sessions = total_sessions

        # Runtime state
        self.current_case_id = ""
        self.current_session_num = 0
        self.session_map = {}
        self.stage_stats = {
            "user_concepts": "pending",
            "assistant_concepts": "pending",
            "mapping": "pending",
            "pruning": "pending",
        }
        self.current_turn_num = 1
        self.current_interaction_index = -1
        self.interactions = []
        self.turns_processed_in_current_session = 0

    def _update_status(self, status_msg: str):
        if self.case_idx is not None and self.worker_id is not None:
            with self.dashboard_lock:
                self.worker_statuses[self.worker_id] = (
                    f"[{self.case_idx}/{self.total_cases}] {self.current_case_id} - {status_msg}"
                )
                self.draw_dashboard()

    def case_started(self, case: BenchmarkCase) -> None:
        self.current_case_id = case.case_id
        self.interactions = case.interactions
        self.total_interactions = len(case.interactions)
        self.current_interaction_index = -1
        self.turns_processed_in_current_session = 0

        # Map session IDs to chronological indices
        sessions_ordered = []
        for inter in case.interactions:
            sid = inter.session_id
            if sid and sid not in sessions_ordered:
                sessions_ordered.append(sid)
        self.session_map = {sid: idx + 1 for idx, sid in enumerate(sessions_ordered)}

        start_prefix = (
            f"[{self.case_idx}/{self.total_cases}] Starting {case.case_id}..."
            if (self.case_idx is not None and self.total_cases is not None)
            else f"[{case.case_id}] Starting..."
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
        new_session_num = self.session_map.get(interaction.session_id, 1)
        if new_session_num != self.current_session_num or index == 0:
            self.log_fn(f"  [{new_session_num}/{self.total_sessions}] Session {interaction.session_id}")
            self.current_session_num = new_session_num

        self._update_status(
            f"S{self.current_session_num}/{self.total_sessions}: checking/skipping existing notes"
        )
        self.stage_stats = {
            "user_concepts": "pending",
            "assistant_concepts": "pending",
            "mapping": "pending",
            "pruning": "pending",
        }
        self.current_turn_num = interaction.note_ordinal or 1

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
            f"S{self.current_session_num}/{self.total_sessions} T{self.current_turn_num}: User={u_stat} Assist={a_stat} Map={m_stat} Prune={p_stat}"
        )

    def interaction_completed(
        self,
        result: InteractionIngestionResult,
    ) -> None:
        self.turns_processed_in_current_session += 1
        
        if result.skipped_existing:
            sys.stdout.write(".")
            sys.stdout.flush()
        else:
            u_stat = result.stage_status.get("user_concepts", "complete")
            a_stat = result.stage_status.get("assistant_concepts", "complete")
            m_stat = result.stage_status.get("mapping", "complete")
            p_stat = result.stage_status.get("pruning", "complete")
            prefix = (
                f"[{self.case_idx}/{self.total_cases} {self.current_case_id}]"
                if (self.case_idx is not None and self.total_cases is not None)
                else f"[{self.current_case_id}]"
            )
            self.log_fn(
                f"{prefix} S{self.current_session_num}/{self.total_sessions} T{self.current_turn_num}: User={u_stat} Assist={a_stat} Map={m_stat} Prune={p_stat}"
            )
            self._update_status(
                f"S{self.current_session_num}/{self.total_sessions} T{self.current_turn_num}: User={u_stat} Assist={a_stat} Map={m_stat} Prune={p_stat}"
            )

        # Print session ending summary if session ended
        is_last = (self.current_interaction_index == self.total_interactions - 1)
        next_session_diff = False
        if not is_last:
            next_inter = self.interactions[self.current_interaction_index + 1]
            current_inter = self.interactions[self.current_interaction_index]
            next_session_diff = (next_inter.session_id != current_inter.session_id)

        if is_last or next_session_diff:
            self.log_fn(f" {self.turns_processed_in_current_session} turns saved.")
            self.turns_processed_in_current_session = 0

    def case_completed(self, result: IngestionCaseResult) -> None:
        pass


def make_longmemeval_pipeline_factory(
    llm,
    structural_failure_tracker,
    no_cache: bool = False,
    refresh_cache: bool = False,
    provider_attempts: int = 6,
    validation_attempts: int = 3,
    provider: Optional[str] = None,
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
        rendering_mode="default",
        sleep_fn=sleep_fn,
    )


def make_longmemeval_store_factory() -> Callable[[Path], FileTagGraphStore]:
    """Create a TagGraph store factory."""
    return lambda case_dir: FileTagGraphStore(case_dir)


class FatalRunError(Exception):
    """Signals that ingestion should terminate immediately."""
    pass


# Global tracking for concurrent drawing
import threading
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
        # Clear screen below/above if necessary
        if first_draw:
            sys.stdout.write("\n" * (len(worker_statuses) + 2))
            sys.stdout.flush()
            first_draw = False

        sys.stdout.write(f"\033[{len(worker_statuses) + 2}A")
        sys.stdout.write("=" * 70 + "\n")
        sys.stdout.write(f"LongMemEval Ingestion Workers Status ({total_completed}/{total_cases_count} cases done):\n")
        for i, status in enumerate(worker_statuses):
            sys.stdout.write(f"  Worker {i}: {status}\n")
        sys.stdout.write("=" * 70 + "\n")
        sys.stdout.flush()


def run_longmemeval_ingestion(
    *,
    cases_to_run: Sequence[BenchmarkCase],
    base_out_dir: Path,
    llm: Any,
    provider: str,
    workers: int,
    no_cache: bool = False,
    refresh_cache: bool = False,
    provider_attempts: int = 3,
    validation_attempts: int = 3,
    case_attempts: int = 3,
) -> CaseRunSummary:
    """Orchestrates sequential or concurrent LongMemEval cases ingestion."""
    global total_cases_count, worker_statuses, total_completed, total_failed, first_draw, dashboard_enabled, GLOBAL_METRICS
    total_cases_count = len(cases_to_run)
    worker_statuses = ["Idle"] * workers
    total_completed = 0
    total_failed = 0
    first_draw = True
    dashboard_enabled = workers > 1 and sys.stdout.isatty()
    GLOBAL_METRICS = {}

    structural_failure_tracker = StructuralFailureTracker(failure_limit=8)

    def process_one_case_with_retries(case, case_idx, total, worker_id=None):
        from src.evaluations.benchmarks.longmemeval import LongMemEvalAdapter
        adapter = LongMemEvalAdapter()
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
                total_sessions = len(set(inter.session_id for inter in case.interactions))
                progress_reporter = LongMemEvalProgressReporter(
                    case_idx=case_idx,
                    total_cases=total,
                    worker_id=worker_id,
                    dashboard_lock=dashboard_lock,
                    worker_statuses=worker_statuses,
                    draw_dashboard=draw_dashboard,
                    log_fn=log_fn,
                    total_sessions=total_sessions
                )
                
                runner = BenchmarkIngestionRunner(
                    pipeline_factory=make_longmemeval_pipeline_factory(
                        llm=llm,
                        structural_failure_tracker=structural_failure_tracker,
                        no_cache=no_cache,
                        refresh_cache=refresh_cache,
                        provider_attempts=provider_attempts,
                        validation_attempts=validation_attempts,
                        provider=provider,
                    ),
                    store_factory=make_longmemeval_store_factory(),
                    config=BenchmarkIngestionConfig(
                        resume=True,
                        candidate_free_tag="system/no_memory_worthy_content"
                    ),
                    progress_reporter=progress_reporter,
                    log_fn=log_fn
                )

                # Calculate current prompt hashes
                import hashlib
                from src.methods.tag_graph.prompts import (
                    USER_CONCEPT_PROMPT,
                    CONCEPT_MAPPING_PROMPT,
                    PRUNING_PROMPT,
                )
                prompt_hashes = {
                    "user": hashlib.sha256(USER_CONCEPT_PROMPT.encode("utf-8")).hexdigest()[:16],
                    "mapping": hashlib.sha256(CONCEPT_MAPPING_PROMPT.encode("utf-8")).hexdigest()[:16],
                    "pruning": hashlib.sha256(PRUNING_PROMPT.encode("utf-8")).hexdigest()[:16],
                }
                expected_model = getattr(llm, "model_name", getattr(llm, "model", "unknown"))

                config_data = {
                    "provider": provider,
                    "model": expected_model,
                    "rendering_mode": "default",
                    "prompt_hashes": prompt_hashes,
                    "note_identity_version": "reserved_slots_v1",
                }
                from src.evaluations.ingestion.manifest import (
                    compute_config_fingerprint,
                    read_ingestion_manifest,
                    validate_manifest_for_resume,
                    IngestionManifest,
                    write_ingestion_manifest,
                )
                expected_fingerprint = compute_config_fingerprint(config_data)

                # Resume check: do not infer four-pass merely because a directory lacks a manifest
                if len(list(case_dir.glob("*.md"))) > 0:
                    manifest_path = case_dir / "ingestion_manifest.json"
                    if not manifest_path.exists():
                        raise ValueError(f"Resume rejected: case {case.case_id} directory has existing notes but lacks a manifest.")
                    else:
                        existing = read_ingestion_manifest(manifest_path)
                        validate_manifest_for_resume(
                            existing,
                            expected_benchmark="longmemeval",
                            expected_mode="four-pass",
                            expected_case_id=case.case_id,
                            expected_provider=provider,
                            expected_model=expected_model,
                            expected_pipeline_version="four_pass_hierarchical_v1",
                            expected_hashes=prompt_hashes,
                            expected_config_fingerprint=expected_fingerprint,
                            expected_note_identity_version="reserved_slots_v1",
                        )
                manifest = IngestionManifest(
                    manifest_version=1,
                    benchmark="longmemeval",
                    case_id=case.case_id,
                    ingestion_mode="four-pass",
                    rendering_mode="default",
                    input_modality="text",
                    pipeline_version="four_pass_hierarchical_v1",
                    prompt_hashes=prompt_hashes,
                    provider=provider,
                    model=expected_model,
                    config_fingerprint=expected_fingerprint,
                    note_identity_version="reserved_slots_v1",
                )
                write_ingestion_manifest(manifest, case_dir / "ingestion_manifest.json")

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
                        # Cancel remaining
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


def _process_one_case_impl(
    case,
    base_out_dir: Path,
    llm,
    provider: str,
    no_cache: bool = False,
    refresh_cache: bool = False,
    verbose: bool = True,
    case_idx: int = 1,
    total_cases: int = 1,
    worker_id: Optional[int] = None,
    log_file=None,
) -> dict:
    from src.evaluations.benchmarking.contracts import BenchmarkCase
    from src.evaluations.benchmarks.longmemeval import canonical_case_from_legacy_test_case
    from src.methods.tag_graph.ingestion.circuit_breaker import StructuralFailureTracker
    from src.evaluations.ingestion.runner import BenchmarkIngestionRunner, BenchmarkIngestionConfig

    if not isinstance(case, BenchmarkCase):
        bm_case = canonical_case_from_legacy_test_case(case, source_index=case_idx or 0)
    else:
        bm_case = case

    case_dir = base_out_dir / bm_case.case_id
    case_dir.mkdir(parents=True, exist_ok=True)

    def log_fn(msg: str):
        if log_file and hasattr(log_file, "closed") and not log_file.closed:
            log_file.write(msg + "\n")
            log_file.flush()
        if verbose:
            print(msg, flush=True)

    tracker = StructuralFailureTracker(failure_limit=8)

    def pipeline_factory(case_dir, log_fn):
        from src.evaluations.ingestion.pipeline_factory import create_case_ingestion_pipeline
        return create_case_ingestion_pipeline(
            llm=llm,
            case_dir=case_dir,
            log_fn=log_fn,
            structural_failure_tracker=tracker,
            no_cache=no_cache,
            refresh_cache=refresh_cache,
            provider_attempts=6,
            validation_attempts=3,
        )

    store_factory = make_longmemeval_store_factory()
    runner = BenchmarkIngestionRunner(
        pipeline_factory=pipeline_factory,
        store_factory=store_factory,
        config=BenchmarkIngestionConfig(resume=True, candidate_free_tag="system/no_memory_worthy_content"),
        log_fn=log_fn,
    )
    result = runner.ingest_case(bm_case, output_dir=case_dir)
    store = store_factory(case_dir)
    onto_size = len(store.current_tags())
    ret = {
        "question_id": bm_case.case_id,
        "case_id": bm_case.case_id,
        "turns": result.processed_count,
        "ontology": onto_size,
        "ontology_size": onto_size,
    }
    ret.update(result.metrics)
    return ret


def process_one_case(
    case,
    base_out_dir: Path,
    llm,
    provider: str,
    no_cache: bool = False,
    refresh_cache: bool = False,
    verbose: bool = True,
    case_idx: int = 1,
    total_cases: int = 1,
    worker_id: Optional[int] = None,
) -> dict:
    return _process_one_case_impl(
        case, base_out_dir, llm, provider, no_cache, refresh_cache, verbose, case_idx, total_cases, worker_id
    )


def process_one_case_with_retries(
    case,
    base_out_dir: Path,
    llm,
    provider: str,
    no_cache: bool = False,
    refresh_cache: bool = False,
    verbose: bool = True,
    case_idx: int = 1,
    total_cases: int = 1,
    worker_id: Optional[int] = None,
) -> dict:
    from src.evaluations.ingestion.retry import CaseRetryConfig, run_case_with_retry

    def operation():
        return process_one_case(
            case, base_out_dir, llm, provider,
            no_cache=no_cache, refresh_cache=refresh_cache, verbose=verbose,
            case_idx=case_idx, total_cases=total_cases, worker_id=worker_id
        )

    retry_config = CaseRetryConfig(max_attempts=3)
    case_id = getattr(case, "case_id", getattr(case, "question_id", "unknown"))
    return run_case_with_retry(
        operation,
        case_id=case_id,
        config=retry_config,
        is_transient_fn=is_transient_exception,
    )


def map_notes_to_sessions(case, case_dir: Path, note_identity_version: Optional[str] = None) -> dict[str, str]:
    """Deterministic prefix-matching to map note filenames to original session_ids."""
    if note_identity_version is None:
        manifest_path = case_dir / "ingestion_manifest.json"
        if manifest_path.exists():
            try:
                import json
                with open(manifest_path, "r", encoding="utf-8") as f:
                    manifest_data = json.load(f)
                    note_identity_version = manifest_data.get("note_identity_version")
            except Exception as e:
                raise ValueError(f"Invalid ingestion manifest for case: {e}") from e

    if note_identity_version is None:
        note_identity_version = "compact_v0"

    if note_identity_version not in ("compact_v0", "reserved_slots_v1"):
        raise ValueError(f"Unsupported note-identity version '{note_identity_version}'.")

    note_to_session = {}
    sorted_sessions = sorted(case.sessions, key=lambda s: s.as_datetime())
    day_counters = {}

    for session in sorted_sessions:
        s_date = session.as_date()
        if not s_date:
            continue
        s_date_str = s_date.isoformat()

        turns = session.turns
        for t_idx in range(0, len(turns), 2):
            user_turn = turns[t_idx] if t_idx < len(turns) else ""
            user_text = getattr(user_turn, "content", user_turn) or ""
            if not isinstance(user_text, str):
                user_text = str(user_text)
            if note_identity_version == "compact_v0" and (not user_text or not user_text.strip()):
                continue

            day_counters[s_date_str] = day_counters.get(s_date_str, 0) + 1
            turn_num = day_counters[s_date_str]
            prefix = f"{s_date_str}-{turn_num:03d}-"

            for file_path in case_dir.glob(f"{prefix}*.md"):
                if file_path.name != "ontology.md":
                    note_to_session[file_path.name] = session.session_id

    return note_to_session
