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
from typing import Dict, Tuple, Callable, Union, List, Optional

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


from src.evaluations.benchmarking.llm_factory import get_llm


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


def map_notes_to_sessions(case, case_dir: Path, note_identity_version: Optional[str] = None) -> Dict[str, str]:
    """Deterministic prefix-matching to map note filenames to original session_ids."""
    if note_identity_version is None:
        # Try to read from manifest
        manifest_path = case_dir / "ingestion_manifest.json"
        if manifest_path.exists():
            try:
                import json
                with open(manifest_path, "r", encoding="utf-8") as f:
                    manifest_data = json.load(f)
                    note_identity_version = manifest_data.get("note_identity_version")
            except Exception as e:
                raise ValueError(
                    f"Invalid ingestion manifest for case: {e}"
                ) from e
    
    # If still None, we default to compact_v0 for backwards compatibility
    if note_identity_version is None:
        note_identity_version = "compact_v0"

    if note_identity_version not in ("compact_v0", "reserved_slots_v1"):
        raise ValueError(
            f"Unsupported note-identity version '{note_identity_version}'."
        )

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
            user_turn = turns[t_idx] if t_idx < len(turns) else ""
            user_text = getattr(user_turn, "content", user_turn) or ""
            if not isinstance(user_text, str):
                user_text = str(user_text)
            if note_identity_version == "compact_v0" and (not user_text or not user_text.strip()):
                continue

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
    from src.evaluations.benchmarking.case_retry import CaseRetryConfig, run_case_with_retry

    def operation():
        return process_one_case(
            case, base_out_dir, llm, provider,
            no_cache=no_cache, refresh_cache=refresh_cache, verbose=verbose,
            case_idx=case_idx, total_cases=total_cases, worker_id=worker_id
        )

    def on_attempt(num, total):
        pass

    def on_retry(num, exc, wait_sec):
        import random
        # Apply random jitter matching original timing
        jitter_wait = wait_sec + random.uniform(0, 15)
        
        if worker_id is not None:
            with dashboard_lock:
                worker_statuses[worker_id] = (
                    f"[{case_idx}/{total_cases}] {case.case_id if hasattr(case, 'case_id') else case.question_id} - "
                    f"provider failure; case retry "
                    f"{num + 1}/3"
                )
                draw_dashboard()
        else:
            print(
                f"[{case_idx}/{total_cases}] {case.case_id if hasattr(case, 'case_id') else case.question_id} - "
                f"provider failure; case retry {num + 1}/3. Waiting...",
                flush=True
            )
        time.sleep(jitter_wait)

    config = CaseRetryConfig(
        max_attempts=3,
        initial_wait_seconds=60.0,
        backoff_multiplier=2.0,
        max_wait_seconds=120.0
    )

    return run_case_with_retry(
        operation,
        case_id=case.case_id if hasattr(case, 'case_id') else case.question_id,
        config=config,
        is_transient_fn=is_transient_exception,
        sleep_fn=lambda x: None,
        on_attempt=on_attempt,
        on_retry=on_retry
    )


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
        return _process_one_case_impl(case, base_out_dir, llm, provider, no_cache, refresh_cache, verbose, case_idx,
                                      total_cases,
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
                           worker_id: int = None, log_file=None) -> dict:
    from src.evaluations.benchmarking.contracts import BenchmarkCase
    from src.evaluations.benchmarks.longmemeval import canonical_case_from_legacy_test_case

    if not isinstance(case, BenchmarkCase):
        canonical_case = canonical_case_from_legacy_test_case(case, source_index=case_idx or 0)
    else:
        canonical_case = case

    case_dir = base_out_dir / canonical_case.case_id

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

    # Calculate total sessions in case for progress reporting
    sessions_seen = set()
    for inter in canonical_case.interactions:
        sessions_seen.add(inter.session_id)
    total_sessions = len(sessions_seen)

    from src.evaluations.longmemeval_runtime import (
        LongMemEvalProgressReporter,
        make_longmemeval_pipeline_factory,
        make_longmemeval_store_factory,
    )

    progress_reporter = LongMemEvalProgressReporter(
        case_idx=case_idx,
        total_cases=total_cases,
        worker_id=worker_id,
        dashboard_lock=dashboard_lock,
        worker_statuses=worker_statuses,
        draw_dashboard=draw_dashboard,
        log_fn=log_fn,
        total_sessions=total_sessions
    )

    from src.evaluations.benchmarking.ingestion_runner import (
        BenchmarkIngestionRunner,
        BenchmarkIngestionConfig,
    )

    pipeline_factory = make_longmemeval_pipeline_factory(
        llm=llm,
        structural_failure_tracker=structural_failure_tracker,
        no_cache=no_cache,
        refresh_cache=refresh_cache
    )

    store_factory = make_longmemeval_store_factory()

    runner = BenchmarkIngestionRunner(
        pipeline_factory=pipeline_factory,
        store_factory=store_factory,
        config=BenchmarkIngestionConfig(
            resume=True,
            candidate_free_tag="system/no_memory_worthy_content"
        ),
        progress_reporter=progress_reporter,
        log_fn=log_fn
    )

    log(f"\n--- Case: {canonical_case.case_id} ({canonical_case.metadata.get('question_type', 'unknown')}) ---")

    result = runner.ingest_case(
        canonical_case,
        output_dir=case_dir
    )

    # 17. Replace Global Metric Updates
    from src.evaluations.benchmarking.metrics_aggregation import add_ingestion_metrics
    with global_metrics_lock:
        add_ingestion_metrics(GLOBAL_METRICS, result.metrics)

    # 19. Replace Generic Diagnostics
    from src.evaluations.benchmarking.diagnostics import analyze_case_directory
    diag = analyze_case_directory(case_dir)

    num_top_level_parents = diag.num_top_level_parents
    pct_depth_ge_2 = diag.pct_depth_ge_2
    avg_depth = diag.avg_depth
    flat_tags_count = diag.flat_tags_count
    extraction_failures_count = diag.extraction_failures_count

    store = store_factory(case_dir)
    onto_size = len(store.current_tags())

    diag_prefix = f"[{case_idx}/{total_cases} {canonical_case.case_id}]" if (
            case_idx is not None and total_cases is not None) else f"[{canonical_case.case_id}]"
    log_fn(
        f"{diag_prefix} [DIAGNOSTICS] Case {canonical_case.case_id}: Pct Depth>=2: {pct_depth_ge_2:.1f}% | Avg Depth: {avg_depth:.2f} | Top-level Parents: {num_top_level_parents} | Flat Tags: {flat_tags_count} | Extraction Failures: {extraction_failures_count}"
    )
    log(f"  Final ontology size: {onto_size} tags.")

    return {"question_id": canonical_case.case_id, "turns": result.processed_count, "ontology": onto_size}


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
    cache_group.add_argument("--no-cache", action="store_true",
                             help="Disable prompt caching (do not read and do not write)")
    cache_group.add_argument("--refresh-cache", action="store_true",
                             help="Ignore existing cache entries, but write new responses back to the cache")
    parser.add_argument("--no-json-mode", action="store_true", help="Disable strict JSON mode")
    parser.add_argument("--extraction-version", default="four_pass_hierarchical_v1",
                        help="Version of the extraction method/prompts to isolate outputs")
    parser.add_argument("--workers", type=int, default=1,
                        help="Number of cases to ingest in parallel.")

    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    dataset_name = dataset_path.stem
    model_name = args.model.replace("/", "_").replace(":", "_")
    base_out_dir = Path(
        f"data/longmemeval/{dataset_name}/tag_graph/{args.provider}/{model_name}/{args.extraction_version}")

    from src.evaluations.cli_contracts import CaseSelection, CacheMode, IngestionOptions
    from src.evaluations.ingest_benchmark import run_ingestion

    if args.no_cache:
        cache_mode = CacheMode.DISABLED
    elif args.refresh_cache:
        cache_mode = CacheMode.REFRESH
    else:
        cache_mode = CacheMode.DEFAULT

    selection = CaseSelection(limit=args.limit)

    options = IngestionOptions(
        benchmark="longmemeval",
        dataset_path=dataset_path,
        output_root=base_out_dir,
        split=None,
        selection=selection,
        provider=args.provider,
        model=args.model,
        workers=args.workers,
        ingestion_mode="four-pass",
        cache_mode=cache_mode,
        provider_attempts=3,
        validation_attempts=3,
        case_attempts=3
    )

    runtime_options = {
        "api_key": args.api_key,
        "url": args.url,
        "no_json_mode": args.no_json_mode
    }

    summary = run_ingestion(options, runtime_options)
    
    return f"{summary.succeeded_cases} cases, {dataset_name} -> {base_out_dir}"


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
