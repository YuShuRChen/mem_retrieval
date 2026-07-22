import sys
from pathlib import Path
# Add project root to sys.path
_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import os
import re
import json
import argparse
import time
import subprocess
import threading
import queue
from typing import Dict, Tuple, Callable, Union, List


from src.methods.tag_graph.ingestion.errors import StructuralResponseError


from src.methods.tag_graph.ingestion.circuit_breaker import FatalRunError


def _load_dotenv(path: Path) -> None:
    """Minimal .env loader (no external dependency). Existing env vars win."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key, val = key.strip(), val.strip().strip('"').strip("'")
        os.environ.setdefault(key, val)


_load_dotenv(_REPO / ".env")

from src.evaluations.longmemeval_loader import load_dataset
# from src.llm.lmstudio import LMStudio

from src.llm.base import LLMClient
from src.methods.tag_graph.graph import TagGraph

HTTP_TRANSIENT_CODES = ("429", "500", "502", "503", "504")

TRANSIENT_PHRASES = (
    "rate limit",
    "ratelimit",
    "timeout",
    "connection error",
    "apiconnectionerror",
    "apitimeouterror",
    "retryerror",
    "no healthy upstream",
    "service unavailable",
    "bad gateway",
    "internal server error",
    "deadlineexceeded",
    "resourceexhausted",
)


def is_transient_error_text(text: str) -> bool:
    text = text.lower()

    if any(phrase in text for phrase in TRANSIENT_PHRASES):
        return True

    return any(
        re.search(rf"\b{code}\b", text)
        for code in HTTP_TRANSIENT_CODES
    )


def is_transient_exception(exc: Exception) -> bool:
    if isinstance(exc, (json.JSONDecodeError, ValueError, TypeError)):
        return False
    return is_transient_error_text(
        f"{exc} {type(exc).__name__}"
    )


TRANSIENT_ERRORS = {
    "gemini": [],
    "openai": [],
    "vllm": [],
    "lmstudio": [],
}


def get_llm(provider: str, model: str, api_key: str = None, base_url: str = None, json_mode: bool = True) -> LLMClient:
    """Factory to create the appropriate LLM client."""
    if provider == "gemini":
        from src.llm.gemini import Gemini
        key = api_key or os.environ.get("GEMINI_API_KEY")
        if not key:
            raise ValueError("GEMINI_API_KEY missing. Provide via --api-key or environment.")
        return Gemini(api_key=key, model_name=model)

    elif provider in ["openai", "vllm", "lmstudio"]:
        from src.llm.openai import OpenAILikeClient
        # Default keys for local providers if not specified
        default_key = "EMPTY" if provider in ["vllm", "lmstudio"] else None
        key = api_key or os.environ.get("OPENAI_API_KEY") or default_key

        if not key and provider == "openai":
            raise ValueError("OPENAI_API_KEY missing. Provide via --api-key or environment.")

        # For NRP (openai provider) fall back to the Nautilus endpoint when no --url given.
        # Passing base_url=None would override the client default and hit api.openai.com.
        if base_url is None and provider == "openai":
            base_url = "https://ellm.nrp-nautilus.io/v1"

        return OpenAILikeClient(model=model, base_url=base_url, api_key=key, json_mode=json_mode, timeout=120.0)

    elif provider == "mock":
        from src.llm.dummy import DummyLLMClient
        return DummyLLMClient()

    else:
        raise ValueError(f"Unknown provider: {provider}")


# Best-effort iMessage notifier. Calls ./alert.sh (sends via Messages.app when
# $ALERT_TO is set). Swallows every error so a notification problem can never
# take down a long ingest run.
_ALERT_SH = _REPO / "alert.sh"


def notify(message: str) -> None:
    """Send a macOS text notification via the SendText Shortcut."""
    try:
        subprocess.run(["shortcuts", "run", "SendText"],
                       input=message.encode("utf-8"),
                       timeout=30, check=False, capture_output=True)
    except Exception:
        pass


def get_cache_path(prompt: str, cache_dir: Path) -> Path:
    """Generate a unique cache path based on the prompt hash."""
    from src.evaluations.ingestion_cache import CasePromptCache
    return CasePromptCache(cache_dir).path_for(prompt)


def map_notes_to_sessions(case, case_dir: Path) -> Dict[str, str]:
    """Deterministic prefix-matching to map note filenames to original session_ids."""
    note_to_session = {}

    # Sort sessions by full datetime (matching ingestion order)
    sorted_sessions = sorted(case.sessions, key=lambda s: s.as_datetime())
    day_counters = {}

    for session in sorted_sessions:
        s_date = session.as_date()
        if not s_date:
            continue
        s_date_str = s_date.isoformat()

        # Turn list contains pairs of [User, Assistant]
        turns = session.turns
        for t_idx in range(0, len(turns), 2):
            # Increment the counter for this specific date
            day_counters[s_date_str] = day_counters.get(s_date_str, 0) + 1
            turn_num = day_counters[s_date_str]
            prefix = f"{s_date_str}-{turn_num:03d}-"

            # Find the actual note file on disk that starts with this prefix
            for file_path in case_dir.glob(f"{prefix}*.md"):
                if file_path.name != "ontology.md":
                    note_to_session[file_path.name] = session.session_id

    return note_to_session


from src.methods.tag_graph.ingestion.validation import extract_json_with_key, remove_format_characters


from src.methods.tag_graph.ingestion.circuit_breaker import (
    StructuralFailureTracker,
    FatalRunError,
    resolve_ingestion_stage
)

structural_failure_tracker = StructuralFailureTracker(failure_limit=8)
fatal_run_event = structural_failure_tracker.fatal_event

from collections.abc import MutableMapping, Mapping

class IngestionTrackerDict(MutableMapping):
    def __init__(self, tracker):
        self._tracker = tracker

    def __getitem__(self, key):
        if key not in self._tracker.STAGES:
            raise KeyError(key)
        return self._tracker.count(key)

    def __setitem__(self, key, value):
        with self._tracker._lock:
            if key not in self._tracker.STAGES:
                raise KeyError(key)
            self._tracker._counts[key] = value

    def __delitem__(self, key):
        raise NotImplementedError("Cannot delete keys from IngestionTrackerDict")

    def __iter__(self):
        return iter(self._tracker.STAGES)

    def __len__(self):
        return len(self._tracker.STAGES)

    def __eq__(self, other):
        if not isinstance(other, Mapping):
            return NotImplemented
        return dict(self.items()) == dict(other.items())

consecutive_structural_failures = IngestionTrackerDict(structural_failure_tracker)


def increment_consecutive_structural_failures(expected_key):
    stage = resolve_ingestion_stage(expected_key)
    structural_failure_tracker.record_structural_failure(stage)


def reset_consecutive_structural_failures(expected_key):
    stage = resolve_ingestion_stage(expected_key)
    structural_failure_tracker.reset(stage)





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
        expected_key: Union[str, list, tuple] = None
) -> Tuple[str, bool]:
    """Execute LLM generation, returning output text and a cache-hit indicator boolean.
    
    If validator is provided, it must successfully validate the parsed JSON dict
    otherwise the response is considered failed and is retried (avoiding caching malformed responses).
    """
    from src.evaluations.ingestion_cache import CasePromptCache
    from src.evaluations.ingestion_artifacts import IngestionArtifactWriter
    from src.methods.tag_graph.ingestion.stage_runner import IngestionStageRunner

    cache = CasePromptCache(cache_path.parent)
    artifact_writer = IngestionArtifactWriter(cache_path.parent)

    runner = IngestionStageRunner(
        llm=llm,
        cache=cache,
        artifact_writer=artifact_writer,
        structural_failure_tracker=structural_failure_tracker,
        log_fn=log_fn,
        provider_attempts=max_retries,
        validation_attempts=3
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
        context_log=context_log
    )

    return result.text, result.cached


from src.methods.tag_graph.ingestion.concepts import (
    add_candidate_ids,
    validate_concepts,
    extract_user_concepts as _extract_user_concepts,
    extract_assistant_concepts as _extract_assistant_concepts,
)

def extract_user_concepts(
        llm, user_text: str, history_context: str, case_dir: Path, no_cache: bool, provider_errors: list,
        context_log: str = "", log_fn: Callable[[str], None] = print, refresh_cache: bool = False
) -> Tuple[list, bool]:
    # Compatibility shim for external callers. New code should import
    # src.methods.tag_graph.ingestion.concepts.extract_user_concepts.
    from src.evaluations.ingestion_cache import CasePromptCache
    from src.evaluations.longmemeval_ingestion import NullCache, RefreshCache
    from src.evaluations.ingestion_artifacts import IngestionArtifactWriter
    from src.methods.tag_graph.ingestion.stage_runner import IngestionStageRunner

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
        validation_attempts=3
    )

    res = _extract_user_concepts(
        runner=runner,
        user_text=user_text,
        history_context=history_context,
        cache_dir=case_dir,
        context_log=context_log,
        log_fn=log_fn
    )
    return res.concepts, res.cached


def extract_assistant_concepts(
        llm, user_text: str, assistant_text: str, case_dir: Path, no_cache: bool, provider_errors: list,
        context_log: str = "", log_fn: Callable[[str], None] = print, refresh_cache: bool = False
) -> Tuple[list, bool]:
    # Compatibility shim for external callers. New code should import
    # src.methods.tag_graph.ingestion.concepts.extract_assistant_concepts.
    from src.evaluations.ingestion_cache import CasePromptCache
    from src.evaluations.longmemeval_ingestion import NullCache, RefreshCache
    from src.evaluations.ingestion_artifacts import IngestionArtifactWriter
    from src.methods.tag_graph.ingestion.stage_runner import IngestionStageRunner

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
        validation_attempts=3
    )

    res = _extract_assistant_concepts(
        runner=runner,
        user_text=user_text,
        assistant_text=assistant_text,
        cache_dir=case_dir,
        context_log=context_log,
        log_fn=log_fn
    )
    return res.concepts, res.cached


from src.methods.tag_graph.ingestion.mapping import (
    map_concepts,
    enrich_mappings,
)

def map_concepts_to_proposed_tags(
        llm, candidates: list, current_tags: list, user_text: str, assistant_text: str,
        case_dir: Path, no_cache: bool, provider_errors: list,
        context_log: str = "", log_fn: Callable[[str], None] = print, refresh_cache: bool = False
) -> Tuple[list, bool]:
    # Compatibility shim for external callers. New code should import
    # src.methods.tag_graph.ingestion.mapping.map_concepts.
    from src.evaluations.ingestion_cache import CasePromptCache
    from src.evaluations.longmemeval_ingestion import NullCache, RefreshCache
    from src.evaluations.ingestion_artifacts import IngestionArtifactWriter
    from src.methods.tag_graph.ingestion.stage_runner import IngestionStageRunner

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
        validation_attempts=3
    )

    res = map_concepts(
        runner=runner,
        candidates=candidates,
        current_tags=current_tags,
        user_text=user_text,
        assistant_text=assistant_text,
        context_log=context_log,
        log_fn=log_fn
    )

    metrics = res.metrics
    if metrics:
        with global_metrics_lock:
            GLOBAL_METRICS["pass3_proposed"] += metrics.get("proposed", 0)
            GLOBAL_METRICS["pass3_retained"] += metrics.get("retained", 0)
            GLOBAL_METRICS["pass3_discarded"] += metrics.get("discarded", 0)
            GLOBAL_METRICS["pass3_expected"] += metrics.get("expected_candidates", 0)
            GLOBAL_METRICS["pass3_lost"] += metrics.get("lost_candidates", 0)
        discarded = metrics.get("discarded", 0)
        lost_candidates = metrics.get("lost_candidates", 0)
        if discarded > 0 or lost_candidates > 0:
            lost_ids = metrics.get("lost_candidate_ids", [])
            prefix = f"[{context_log}] " if context_log else ""
            log_fn(
                f"  {prefix}[SOFT FALLBACK] Pass 3 Mappings: proposed={metrics.get('proposed', 0)}, retained={metrics.get('retained', 0)}, discarded={discarded}. Expected candidates: {metrics.get('expected_candidates', 0)}, Lost: {lost_candidates} {lost_ids}")

    return res.mappings, res.cached


from src.methods.tag_graph.ingestion.pruning import prune_mappings

def prune_and_canonicalize_tags(
        llm, proposed_mappings: list, current_tags: list,
        case_dir: Path, no_cache: bool, provider_errors: list,
        context_log: str = "", log_fn: Callable[[str], None] = print, refresh_cache: bool = False
) -> Tuple[dict, bool]:
    # Compatibility shim for external callers. New code should import
    # src.methods.tag_graph.ingestion.pruning.prune_mappings.
    from src.evaluations.ingestion_cache import CasePromptCache
    from src.evaluations.longmemeval_ingestion import NullCache, RefreshCache
    from src.evaluations.ingestion_artifacts import IngestionArtifactWriter
    from src.methods.tag_graph.ingestion.stage_runner import IngestionStageRunner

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
        validation_attempts=3
    )

    res = prune_mappings(
        runner=runner,
        proposed_mappings=proposed_mappings,
        current_tags=current_tags,
        context_log=context_log,
        log_fn=log_fn
    )

    metrics = res.metrics
    if metrics:
        with global_metrics_lock:
            GLOBAL_METRICS["pass4_proposed"] += metrics.get("proposed", 0)
            GLOBAL_METRICS["pass4_retained"] += metrics.get("retained", 0)
            GLOBAL_METRICS["pass4_discarded"] += metrics.get("discarded", 0)
        discarded = metrics.get("discarded", 0)
        if discarded > 0:
            prefix = f"[{context_log}] " if context_log else ""
            log_fn(
                f"  {prefix}[SOFT FALLBACK] Pass 4 Tags: proposed={metrics.get('proposed', 0)}, retained={metrics.get('retained', 0)}, discarded={discarded}")

    return res.tags, res.cached





def process_one_case_with_retries(case, base_out_dir: Path, llm, provider: str,
                                  no_cache: bool = False, refresh_cache: bool = False,
                                  verbose: bool = True,
                                  case_idx: int = None, total_cases: int = None,
                                  worker_id: int = None) -> dict:
    for case_attempt in range(1, 4):
        try:
            return process_one_case(case, base_out_dir, llm, provider,
                                    no_cache, refresh_cache, verbose, case_idx, total_cases, worker_id)
        except Exception as exc:
            if case_attempt >= 3 or not is_transient_exception(exc):
                raise

            if worker_id is not None:
                with dashboard_lock:
                    worker_statuses[worker_id] = (
                        f"[{case_idx}/{total_cases}] {case.question_id} - "
                        f"provider failure; case retry "
                        f"{case_attempt + 1}/3"
                    )
                    draw_dashboard()
            else:
                print(
                    f"[{case_idx}/{total_cases}] {case.question_id} - provider failure; case retry {case_attempt + 1}/3. Waiting...",
                    flush=True)

            import random
            time.sleep(60 * case_attempt + random.uniform(0, 15))


# Thread-safe global progress state for the dashboard and fallback metrics
dashboard_lock = threading.RLock()
global_metrics_lock = threading.Lock()
GLOBAL_METRICS = {
    "pass3_proposed": 0,
    "pass3_retained": 0,
    "pass3_discarded": 0,
    "pass3_expected": 0,
    "pass3_lost": 0,
    "pass4_proposed": 0,
    "pass4_retained": 0,
    "pass4_discarded": 0,
    "turns_zero_surviving_tags": 0,
}
worker_statuses = []
total_completed = 0
total_failed = 0
total_cases_count = 0
first_draw = True
dashboard_enabled = False


def draw_dashboard():
    global first_draw
    if not dashboard_enabled:
        return
    with dashboard_lock:
        lines = []
        lines.append("=== LongMemEval TagGraph Ingest Dashboard ===")
        lines.append(
            f"Progress: {total_completed + total_failed}/{total_cases_count} cases | Success: {total_completed} | Failed: {total_failed}")
        for i, status in enumerate(worker_statuses, start=1):
            lines.append(f"  Worker {i:2d}: {status}")

        if not first_draw:
            sys.stdout.write(f"\033[{len(lines)}A")
        else:
            first_draw = False

        for line in lines:
            sys.stdout.write(f"\r\033[K{line}\n")
        sys.stdout.flush()





def process_one_case(case, base_out_dir: Path, llm, provider: str,
                     no_cache: bool = False, refresh_cache: bool = False,
                     verbose: bool = True,
                     case_idx: int = None, total_cases: int = None,
                     worker_id: int = None) -> dict:
    case_dir = base_out_dir / case.question_id
    case_dir.mkdir(parents=True, exist_ok=True)
    log_file_path = case_dir / "ingestion.log"
    log_file = open(log_file_path, "a", encoding="utf-8")
    try:
        return _process_one_case_impl(case, base_out_dir, llm, provider, no_cache, refresh_cache, verbose, case_idx, total_cases,
                                      worker_id, log_file)
    finally:
        log_file.close()
        if worker_id is not None:
            with dashboard_lock:
                worker_statuses[worker_id] = "Idle"
                draw_dashboard()


def _process_one_case_impl(case, base_out_dir: Path, llm, provider: str,
                           no_cache: bool, refresh_cache: bool = False, verbose: bool = True,
                           case_idx: int = None, total_cases: int = None,
                           worker_id: int = None, log_file = None) -> dict:
    case_dir = base_out_dir / case.question_id

    def update_status(status_msg: str):
        if case_idx is not None and worker_id is not None:
            with dashboard_lock:
                worker_statuses[worker_id] = f"[{case_idx}/{total_cases_count}] {case.question_id} - {status_msg}"
                draw_dashboard()

    def log_fn(msg: str):
        log_file.write(msg + "\n")
        log_file.flush()
        if verbose:
            print(msg, flush=True)

    def log(msg: str, end: str = "\n"):
        log_file.write(msg + end)
        log_file.flush()
        if verbose:
            print(msg, end=end, flush=True)

    from datetime import datetime
    log_file.write(f"\n\n===== INGEST RUN {datetime.now().isoformat()} =====\n")
    log_file.flush()

    update_status("Starting...")
    start_prefix = f"[{case_idx}/{total_cases}] Starting {case.question_id}..." if (
                case_idx is not None and total_cases is not None) else f"[{case.question_id}] Starting..."
    log_fn(start_prefix)

    tg = TagGraph(storage_dir=case_dir, llm=llm)
    provider_errors = TRANSIENT_ERRORS.get(provider, [])

    from src.evaluations.longmemeval_ingestion import create_case_ingestion_pipeline
    pipeline = create_case_ingestion_pipeline(
        llm=llm,
        case_dir=case_dir,
        log_fn=log_fn,
        structural_failure_tracker=structural_failure_tracker,
        no_cache=no_cache,
        refresh_cache=refresh_cache
    )

    log(f"\n--- Case: {case.question_id} ({case.question_type}) ---")

    # Sort sessions by full datetime to ensure perfect chronological order
    sorted_sessions = sorted(case.sessions, key=lambda s: s.as_datetime())

    # Tracks the next available turn index for each specific date
    day_counters = {}
    total_turns = 0

    # Retain the single previous interaction of history context across the complete case (crossing session boundaries)
    previous_user_text = ""
    previous_assistant_text = ""

    # Ingestion diagnostics tracking will be calculated from the final ontology and disk files.

    for s_idx, session in enumerate(sorted_sessions):
        log(f"  [{s_idx + 1}/{len(sorted_sessions)}] Session {session.session_id}")
        update_status(f"S{s_idx + 1}/{len(sorted_sessions)}: checking/skipping existing notes")
        s_date = session.as_date()
        if not s_date:
            raise ValueError(f"Could not parse date '{session.date}' for session {session.session_id}")

        s_date_str = s_date.isoformat()
        turns = session.turns
        turns_processed = 0
        for t_idx in range(0, len(turns), 2):
            # Increment the global counter for this specific day
            day_counters[s_date_str] = day_counters.get(s_date_str, 0) + 1
            turn_num = day_counters[s_date_str]

            user_turn = turns[t_idx]
            assistant_turn = turns[t_idx + 1] if t_idx + 1 < len(turns) else None
            user_text = remove_format_characters(user_turn.content).strip()
            assistant_text = remove_format_characters(assistant_turn.content).strip() if assistant_turn else ""

            # Check if this turn already exists on disk
            prefix = f"{s_date_str}-{turn_num:03d}-"
            if list(case_dir.glob(f"{prefix}*.md")):
                log(".", end="")
                turns_processed += 1
                previous_user_text = user_text
                previous_assistant_text = assistant_text
                continue

            if not user_text:
                continue

            from src.evaluations.longmemeval_ingestion import build_history_context
            history_context = build_history_context(previous_user_text, previous_assistant_text)

            from src.methods.tag_graph.ingestion.contracts import TurnInput
            context_log = f"{case.question_id} S{s_idx + 1} T{turn_num}"
            
            stage_stats = {"user_concepts": "pending", "assistant_concepts": "pending", "mapping": "pending", "pruning": "pending"}
            def status_cb(stage: str, status: str):
                stage_stats[stage] = status
                u_stat = stage_stats["user_concepts"]
                a_stat = stage_stats["assistant_concepts"]
                m_stat = stage_stats["mapping"]
                p_stat = stage_stats["pruning"]
                update_status(
                    f"S{s_idx + 1}/{len(sorted_sessions)} T{turn_num}: User={u_stat} Assist={a_stat} Map={m_stat} Prune={p_stat}"
                )

            result = pipeline.process_turn(
                turn=TurnInput(
                    user_text=user_text,
                    assistant_text=assistant_text,
                    history_context=history_context
                ),
                current_tags=tg.engine.ontology.get_all_tags(),
                context_log=context_log,
                status_callback=status_cb
            )

            from src.evaluations.longmemeval_ingestion import (
                update_global_ingestion_metrics,
                apply_candidate_free_policy,
                prepare_taggraph_response,
                build_conversation_text
            )

            update_global_ingestion_metrics(
                result,
                global_metrics_lock=global_metrics_lock,
                GLOBAL_METRICS=GLOBAL_METRICS,
                context_log=context_log,
                log_fn=log_fn
            )

            warn_prefix = f"[{case_idx}/{total_cases} {case.question_id}]" if (
                        case_idx is not None and total_cases is not None) else f"[{case.question_id}]"
            flat_tags = apply_candidate_free_policy(
                result,
                log_fn=log_fn,
                session_id=session.session_id,
                turn_num=turn_num,
                warn_prefix=warn_prefix,
                global_metrics_lock=global_metrics_lock,
                GLOBAL_METRICS=GLOBAL_METRICS
            )

            merged_json_str = prepare_taggraph_response(flat_tags)

            u_stat = result.stage_status.user_concepts
            a_stat = result.stage_status.assistant_concepts
            m_stat = result.stage_status.mapping
            p_stat = result.stage_status.pruning

            # Print turn progress atomically
            prefix = f"[{case_idx}/{total_cases} {case.question_id}]" if (
                        case_idx is not None and total_cases is not None) else f"[{case.question_id}]"
            log_fn(
                f"{prefix} S{s_idx + 1}/{len(sorted_sessions)} T{turn_num}: User={u_stat} Assist={a_stat} Map={m_stat} Prune={p_stat}"
            )
            update_status(
                f"S{s_idx + 1}/{len(sorted_sessions)} T{turn_num}: User={u_stat} Assist={a_stat} Map={m_stat} Prune={p_stat}"
            )

            conversation_text = build_conversation_text(user_text, assistant_text)

            tg.remember({
                "prompt": conversation_text,
                "response": merged_json_str,
                "file_date": s_date
            })
            turns_processed += 1
            previous_user_text = user_text
            previous_assistant_text = assistant_text

        log(f" {turns_processed} turns saved.")
        total_turns += turns_processed

    onto_size = len(tg.engine.ontology.get_all_tags())

    # Calculate case-level metrics from actual tags attached to notes on disk
    note_tags = set()
    extraction_failures_count = 0

    # Matches tags like "#what:internet/speed" or "#what:duration/1.5_hours_away"
    NOTE_TAG_RE = re.compile(
        r"#(who|what|when|where|why|extra):([a-zA-Z0-9_.-]+(?:/[a-zA-Z0-9_.-]+){1,3})"
    )

    for note_path in case_dir.glob("*.md"):
        if note_path.name == "ontology.md":
            continue
        try:
            content = note_path.read_text(encoding="utf-8")
            if "system/extraction_failed" in content:
                extraction_failures_count += 1

            for category, tag in NOTE_TAG_RE.findall(content):
                if tag != "n/a" and tag.lower() != "me" and tag not in ("system/extraction_failed", "system/no_memory_worthy_content"):
                    note_tags.add(tag)
        except Exception:
            pass

    total_tags_count = 0
    hierarchical_tags_count = 0
    total_depth_sum = 0
    flat_tags_count = 0

    for tag in note_tags:
        total_tags_count += 1
        parts = [part for part in tag.strip("/").split("/") if part]
        depth = len(parts)
        total_depth_sum += depth
        if depth >= 2:
            hierarchical_tags_count += 1
        else:
            flat_tags_count += 1

    pct_depth_ge_2 = (hierarchical_tags_count / total_tags_count * 100) if total_tags_count > 0 else 0.0
    avg_depth = (total_depth_sum / total_tags_count) if total_tags_count > 0 else 0.0

    roots = [node for node, indegree in tg.engine.ontology.graph.in_degree() if indegree == 0]
    num_top_level_parents = len(roots)

    diag_prefix = f"[{case_idx}/{total_cases} {case.question_id}]" if (
                case_idx is not None and total_cases is not None) else f"[{case.question_id}]"
    log_fn(
        f"{diag_prefix} [DIAGNOSTICS] Case {case.question_id}: Pct Depth>=2: {pct_depth_ge_2:.1f}% | Avg Depth: {avg_depth:.2f} | Top-level Parents: {num_top_level_parents} | Flat Tags: {flat_tags_count} | Extraction Failures: {extraction_failures_count}")
    log(f"  Final ontology size: {onto_size} tags.")
    return {"question_id": case.question_id, "turns": total_turns, "ontology": onto_size}


def main():
    parser = argparse.ArgumentParser(description="Convert LongMemEval sessions to TagGraph structured memory.")
    parser.add_argument("--dataset", default="benchmark/longmemeval/longmemeval_s_cleaned.json",
                        help="Path to dataset JSON")
    parser.add_argument("--provider", required=True, choices=["claude", "gemini", "openai", "vllm", "lmstudio", "mock"],
                        help="LLM Provider")
    parser.add_argument("--model", default="gemini-flash-latest", help="Model name")
    parser.add_argument("--api-key", help="API Key (overrides environment)")
    parser.add_argument("--url", help="Base URL for vLLM/LMStudio (e.g. http://localhost:8000/v1)")
    parser.add_argument("--limit", type=int, default=1, help="Limit number of cases to process")
    cache_group = parser.add_mutually_exclusive_group()
    cache_group.add_argument("--no-cache", action="store_true", help="Disable prompt caching (do not read and do not write)")
    cache_group.add_argument("--refresh-cache", action="store_true", help="Ignore existing cache entries, but write new responses back to the cache")
    parser.add_argument("--no-json-mode", action="store_true", help="Disable strict JSON mode")
    parser.add_argument("--extraction-version", default="four_pass_hierarchical_v1",
                        help="Version of the extraction method/prompts to isolate outputs")
    parser.add_argument("--workers", type=int, default=1,
                        help="Number of cases to ingest in parallel (case-level concurrency). "
                             "Capped at 16 (NRP per-user limit). Turns within a case stay sequential.")

    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    dataset_name = dataset_path.stem
    model_name = args.model.replace("/", "_").replace(":", "_")
    base_out_dir = Path(
        f"data/longmemeval/{dataset_name}/tag_graph/{args.provider}/{model_name}/{args.extraction_version}")

    if not dataset_path.exists():
        print(f"Dataset not found at {dataset_path}")
        return

    print(f"Loading dataset: {dataset_path}")
    cases = load_dataset(str(dataset_path))

    # Auth — one client is shared across worker threads (the OpenAI SDK client
    # is thread-safe; only the per-case TagGraph holds mutable state).
    llm = get_llm(args.provider, args.model, api_key=args.api_key, base_url=args.url,
                  json_mode=not args.no_json_mode)
    print(f"Using {args.provider} client ({args.model}) | JSON Mode: {not args.no_json_mode}")

    cases_to_run = cases[:args.limit]
    workers = max(1, min(args.workers, 16, len(cases_to_run)))
    if args.workers > 16:
        print("Note: capping --workers at 16 (NRP per-user concurrency limit).")
    global worker_statuses, total_cases_count, total_completed, total_failed, first_draw, dashboard_enabled
    total_cases_count = len(cases_to_run)
    worker_statuses = ["Idle"] * workers
    total_completed = 0
    total_failed = 0
    first_draw = True
    dashboard_enabled = workers > 1 and sys.stdout.isatty()

    print(f"Processing {total_cases_count} cases with {workers} worker(s)...")

    if workers == 1:
        # Sequential path keeps the detailed inline progress output.
        for idx, case in enumerate(cases_to_run, start=1):
            try:
                process_one_case_with_retries(case, base_out_dir, llm, args.provider,
                                              no_cache=args.no_cache, refresh_cache=args.refresh_cache, verbose=True,
                                              case_idx=idx, total_cases=total_cases_count)
            except FatalRunError as e:
                print(f"\n[FATAL RUN ERROR] Ingestion aborted: {e}")
                raise e
            except Exception as e:
                import traceback
                print("\n[CASE FAILED] Traceback:")
                traceback.print_exc()
                print(f"[CASE FAILED] {case.question_id}: {e}")
    else:
        # Concurrent path: one worker per case, verbose off to keep logs tidy.
        from concurrent.futures import ThreadPoolExecutor, as_completed

        # Allocate worker IDs dynamically
        worker_id_queue = queue.Queue()
        for i in range(workers):
            worker_id_queue.put(i)

        def worker_wrapper(case, idx, total):
            w_id = worker_id_queue.get()
            try:
                return process_one_case_with_retries(case, base_out_dir, llm, args.provider,
                                                     args.no_cache, args.refresh_cache, False, idx, total, w_id)
            finally:
                worker_id_queue.put(w_id)

        # Draw the initial empty dashboard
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
                        with dashboard_lock:
                            total_completed += 1
                            if not dashboard_enabled:
                                print(f"[{done}/{total_cases_count}] done  {r['question_id']}  "
                                      f"({r['turns']} turns, {r['ontology']} tags)", flush=True)
                            else:
                                erase_count = workers + 2
                                sys.stdout.write(f"\033[{erase_count}A")
                                for _ in range(erase_count):
                                    sys.stdout.write("\r\033[K\n")
                                sys.stdout.write(f"\033[{erase_count}A")
                                sys.stdout.write(f"[{done}/{total_cases_count}] done  {r['question_id']}  "
                                                 f"({r['turns']} turns, {r['ontology']} tags)\n")
                                sys.stdout.flush()
                                first_draw = True
                                draw_dashboard()

                    except FatalRunError as e:
                        # Cancel all pending futures immediately
                        for pending_future in futures:
                            pending_future.cancel()
                        raise e
                    except Exception as e:
                        with dashboard_lock:
                            total_failed += 1
                            if not dashboard_enabled:
                                print(f"[{done}/{total_cases_count}] FAILED {case.question_id}: {e}", flush=True)
                            else:
                                erase_count = workers + 2
                                sys.stdout.write(f"\033[{erase_count}A")
                                for _ in range(erase_count):
                                    sys.stdout.write("\r\033[K\n")
                                sys.stdout.write(f"\033[{erase_count}A")
                                sys.stdout.write(f"[{done}/{total_cases_count}] FAILED {case.question_id}: {e}\n")
                                sys.stdout.flush()
                                first_draw = True
                                draw_dashboard()
            except FatalRunError as e:
                print(f"\n[FATAL RUN ERROR] Ingestion aborted in parallel runner: {e}")
                raise e

    print("\n=== Ingestion Fallback & Tag Statistics ===")
    print(
        f"Pass 3 Mappings: Proposed={GLOBAL_METRICS['pass3_proposed']}, Retained={GLOBAL_METRICS['pass3_retained']}, Discarded={GLOBAL_METRICS['pass3_discarded']}, Expected={GLOBAL_METRICS['pass3_expected']}, Lost={GLOBAL_METRICS['pass3_lost']}")
    print(
        f"Pass 4 Tags:     Proposed={GLOBAL_METRICS['pass4_proposed']}, Retained={GLOBAL_METRICS['pass4_retained']}, Discarded={GLOBAL_METRICS['pass4_discarded']}")
    print(f"Turns with zero surviving tags: {GLOBAL_METRICS['turns_zero_surviving_tags']}")
    print("===========================================")

    print(f"\nDone. Exported cases to {base_out_dir}")
    return f"{len(cases_to_run)} cases, {dataset_name} -> {base_out_dir}"


if __name__ == "__main__":
    import socket

    _host = socket.gethostname()
    try:
        _summary = main()
        notify(f"✅ LongMemEval ingest done on {_host}: {_summary}")
    except KeyboardInterrupt:
        notify(f"⚠️ LongMemEval ingest interrupted on {_host}")
        raise
    except Exception as _e:
        notify(f"❌ LongMemEval ingest FAILED on {_host}: {_e}")
        raise
