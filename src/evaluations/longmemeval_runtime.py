import time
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
from src.evaluations.benchmarks.longmemeval import LongMemEvalAdapter
from src.evaluations.ingestion.diagnostics import analyze_case_directory
from src.evaluations.ingestion.metrics import add_ingestion_metrics
from src.evaluations.ingestion.retry import CaseRetryConfig, run_case_with_retry, is_transient_exception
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
from src.evaluations.ingestion.output import (
    IngestionOutput,
    NullIngestionOutput,
)
from src.evaluations.ingestion.resume_progress import (
    build_resumable_work_plan,
)
from src.methods.tag_graph.ingestion.circuit_breaker import StructuralFailureTracker


class LongMemEvalProgressReporter(IngestionProgressReporter):
    """Translates generic progress events into LongMemEval dashboard and log updates."""

    def __init__(
        self,
        case_idx: Optional[int],
        total_cases: Optional[int],
        worker_id: Optional[int],
        log_fn: Callable[[str], None],
        total_sessions: int,
        output: IngestionOutput | None = None,
        provider_attempts: int = 3,
        validation_attempts: int = 3,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.case_idx = case_idx
        self.total_cases = total_cases
        self.worker_id = worker_id
        self.log_fn = log_fn
        self.total_sessions = total_sessions
        self.output = output or NullIngestionOutput()
        self.provider_attempts = provider_attempts
        self.validation_attempts = validation_attempts
        self.clock = clock
        self._status_lock = threading.RLock()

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
        self.current_session_turn_total = 1
        self.current_interaction_index = -1
        self.interactions = []
        self.turns_processed_in_current_session = 0
        self.session_turn_positions = {}
        self.current_stage: str | None = None
        self.current_stage_status = ""
        self.current_provider_attempt = 1
        self.current_validation_attempt = 1
        self.stage_started_at: float | None = None
        self.stage_elapsed_seconds = 0.0
        self.status_note = "Idle"

    _STAGE_DISPLAY = {
        "user_concepts": (1, "User"),
        "assistant_concepts": (2, "Assist"),
        "mapping": (3, "Map"),
        "pruning": (4, "Prune"),
    }

    @staticmethod
    def _format_elapsed(seconds: float) -> str:
        elapsed = max(0, int(seconds))
        hours, remainder = divmod(elapsed, 3600)
        minutes, secs = divmod(remainder, 60)
        if hours:
            return f"{hours:02d}:{minutes:02d}:{secs:02d}"
        return f"{minutes:02d}:{secs:02d}"

    def _render_status(self) -> str:
        with self._status_lock:
            prefix = (
                f"[{self.case_idx}/{self.total_cases}] "
                f"{self.current_case_id}"
            )
            position = (
                f"S{self.current_session_num}/{self.total_sessions} "
                f"T{self.current_turn_num}/"
                f"{self.current_session_turn_total}"
            )
            if self.current_stage is None:
                return f"{prefix} · {position} · {self.status_note}"

            pass_number, pass_name = self._STAGE_DISPLAY[
                self.current_stage
            ]
            started_at = self.stage_started_at
            elapsed = self._format_elapsed(
                self.stage_elapsed_seconds
                if started_at is None
                else self.clock() - started_at
            )
            stage_text = f"P{pass_number}/4 {pass_name}"
            if self.current_stage_status not in ("", "running"):
                stage_text += f" {self.current_stage_status}"
            if self.current_stage_status in ("cache", "skip"):
                return (
                    f"{prefix} · {position} · {stage_text} · {elapsed}"
                )
            return (
                f"{prefix} · {position} · {stage_text} · "
                f"A{self.current_provider_attempt}/"
                f"{self.provider_attempts} · "
                f"V{self.current_validation_attempt}/"
                f"{self.validation_attempts} · {elapsed}"
            )

    def _update_status(self, status_msg: str | None = None):
        if self.case_idx is not None and self.worker_id is not None:
            with self._status_lock:
                if status_msg is not None:
                    self.status_note = status_msg
            self.output.worker_status(
                self.worker_id,
                self._render_status,
            )

    def case_started(self, case: BenchmarkCase) -> None:
        self.current_case_id = case.case_id
        self.interactions = case.interactions
        self.total_interactions = len(case.interactions)
        self.current_interaction_index = -1
        self.turns_processed_in_current_session = 0
        self.output.case_started(case_id=case.case_id)

        # Map session IDs and interaction indexes to session-relative turns.
        sessions_ordered = []
        session_totals = {}
        for inter in case.interactions:
            sid = inter.session_id
            if sid not in sessions_ordered:
                sessions_ordered.append(sid)
            session_totals[sid] = session_totals.get(sid, 0) + 1
        self.session_map = {sid: idx + 1 for idx, sid in enumerate(sessions_ordered)}
        session_seen = {}
        self.session_turn_positions = {}
        for index, inter in enumerate(case.interactions):
            sid = inter.session_id
            session_seen[sid] = session_seen.get(sid, 0) + 1
            self.session_turn_positions[index] = (
                session_seen[sid],
                session_totals[sid],
            )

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
        with self._status_lock:
            (
                self.current_turn_num,
                self.current_session_turn_total,
            ) = self.session_turn_positions.get(
                index,
                (index + 1, total),
            )
            self.current_session_num = new_session_num
            self.current_stage = None
            self.current_stage_status = ""
            self.stage_started_at = None
            self.stage_elapsed_seconds = 0.0
        if new_session_num != self.current_session_num or index == 0:
            self.log_fn(f"  [{new_session_num}/{self.total_sessions}] Session {interaction.session_id}")

        self._update_status("preparing")
        self.stage_stats = {
            "user_concepts": "pending",
            "assistant_concepts": "pending",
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
        with self._status_lock:
            previous_stage = self.current_stage
            self.current_stage = stage
            self.current_stage_status = status
            if status == "running":
                self.stage_started_at = self.clock()
                self.stage_elapsed_seconds = 0.0
                self.current_provider_attempt = 1
                self.current_validation_attempt = 1
            elif self.stage_started_at is not None:
                self.stage_elapsed_seconds = (
                    self.clock() - self.stage_started_at
                )
                self.stage_started_at = None
            elif previous_stage != stage:
                self.stage_elapsed_seconds = 0.0
        self._update_status()

    def stage_attempt(
        self,
        interaction_id: str,
        stage: str,
        attempt_kind: str,
        current: int,
        maximum: int,
    ) -> None:
        with self._status_lock:
            if stage != self.current_stage:
                return
            if attempt_kind == "provider_attempt":
                self.current_provider_attempt = current
                self.provider_attempts = maximum
            elif attempt_kind == "validation_attempt":
                self.current_validation_attempt = current
                self.validation_attempts = maximum
            else:
                return
        self._update_status()

    def interaction_completed(
        self,
        result: InteractionIngestionResult,
    ) -> None:
        self.output.turn_completed(
            case_id=self.current_case_id,
            interaction_id=result.interaction_id,
        )
        self.turns_processed_in_current_session += 1
        
        if result.skipped_existing:
            self.log_fn(
                f"[{self.current_case_id}] S{self.current_session_num}/"
                f"{self.total_sessions} T{self.current_turn_num}: cached"
            )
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
                "turn complete"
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
    provider_attempts: int = 3,
    validation_attempts: int = 3,
    provider: Optional[str] = None,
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
        rendering_mode="default",
        sleep_fn=sleep_fn,
        model_context_limit=model_context_limit,
        model_output_limit=model_output_limit,
    )


def make_longmemeval_store_factory(
    output: IngestionOutput | None = None,
) -> Callable[[Path], FileTagGraphStore]:
    """Create a TagGraph store factory."""
    return lambda case_dir: FileTagGraphStore(case_dir, output=output)


global_metrics_lock = threading.Lock()


from src.evaluations.ingestion.four_pass_runtime import (
    FourPassBenchmarkPolicy,
    run_four_pass_ingestion,
)
from src.evaluations.ingestion.manifest import extraction_prompt_hashes


def make_longmemeval_four_pass_policy() -> FourPassBenchmarkPolicy:
    """Create benchmark policy for LongMemEval four-pass ingestion."""
    return FourPassBenchmarkPolicy(
        benchmark="longmemeval",
        adapter=LongMemEvalAdapter(),
        progress_reporter_factory=LongMemEvalProgressReporter,
        input_modality="text",
        rendering_mode="default",
        note_identity_version="reserved_slots_v1",
        pipeline_factory_creator=make_longmemeval_pipeline_factory,
        store_factory_creator=make_longmemeval_store_factory,
        prompt_hashes_fn=extraction_prompt_hashes,
    )


def run_longmemeval_ingestion(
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
    """Orchestrates sequential or concurrent LongMemEval cases ingestion.

    Delegates execution to shared four_pass_runtime with fail_fast=False and
    is_fatal_exception=is_fatal_ingestion_exception.
    """
    if context is None and (model is None or not str(model).strip()):
        raise ValueError("model is required")

    policy = make_longmemeval_four_pass_policy()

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


def canonical_case_from_legacy_test_case(test_case, *, source_index: int):
    """Helper to convert legacy TestCase object to canonical BenchmarkCase."""
    from src.evaluations.benchmarks.longmemeval import LongMemEvalAdapter
    raw_item = {
        "question_id": test_case.question_id,
        "question_type": test_case.question_type,
        "question": test_case.question,
        "answer": test_case.gold_answer,
        "haystack_session_ids": [s.session_id for s in test_case.sessions],
        "haystack_dates": [s.date for s in test_case.sessions],
        "haystack_sessions": [
            [{"role": t.role, "content": t.content} for t in s.turns]
            for s in test_case.sessions
        ],
        "answer_session_ids": test_case.answer_session_ids
    }
    adapter = LongMemEvalAdapter()
    cases = adapter._parse_records([raw_item])
    case = cases[0]
    case.metadata["source_index"] = source_index
    return case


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
            model_context_limit=65_536,
            model_output_limit=32_768,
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
                if file_path.is_file() and file_path.name != "ontology.md":
                    note_to_session[file_path.name] = session.session_id

    return note_to_session
