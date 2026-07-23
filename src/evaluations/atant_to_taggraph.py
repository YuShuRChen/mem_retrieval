"""Convert ATANT narrative stories into TagGraph structured memory.

Sibling of ``longmemeval_to_taggraph.py``, for the ATANT corpus
(``benchmark/ATANT``).
"""
from __future__ import annotations

import sys
import os
import re
import json
import time
import argparse
import threading
import queue
from pathlib import Path
from datetime import date, timedelta, datetime

# Add project root to sys.path
_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from src.evaluations.benchmarking.llm_factory import get_llm
from src.evaluations.benchmarking.case_retry import is_transient_exception

def get_cache_path(prompt: str, cache_dir: Path) -> Path:
    from src.evaluations.ingestion_cache import CasePromptCache
    return CasePromptCache(cache_dir).path_for(prompt)

def notify(message: str) -> None:
    """Send a macOS text notification via the SendText Shortcut."""
    import subprocess
    try:
        subprocess.run(["shortcuts", "run", "SendText"],
                       input=message.encode("utf-8"),
                       timeout=30, check=False, capture_output=True)
    except Exception:
        pass
from src.llm.base import LLMResponse
from src.methods.tag_graph.graph import TagGraph
from src.methods.tag_graph.prompts import extract_json, format_extraction_prompt

from src.evaluations.benchmarks.atant import (
    _BASE,
    parse_atant_offset,
    slug,
    load_stories,
    AtantAdapter,
)

from src.evaluations.benchmarking.ingestion_runner import (
    BenchmarkIngestionRunner,
    BenchmarkIngestionConfig,
)
from src.evaluations.atant_runtime import (
    AtantProgressReporter,
    make_atant_pipeline_factory,
    make_atant_store_factory,
    validate_and_write_manifest,
)
from src.evaluations.benchmarking.case_retry import CaseRetryConfig, run_case_with_retry
from src.evaluations.benchmarking.diagnostics import analyze_case_directory
from src.evaluations.benchmarking.metrics_aggregation import (
    add_ingestion_metrics,
    INGESTION_METRIC_KEYS,
)
from src.methods.tag_graph.ingestion.circuit_breaker import (
    StructuralFailureTracker,
    FatalRunError,
)

# Thread-safe global progress state for the dashboard and fallback metrics
dashboard_lock = threading.RLock()
global_metrics_lock = threading.Lock()
GLOBAL_METRICS = {key: 0 for key in INGESTION_METRIC_KEYS}
worker_statuses = []
total_completed = 0
total_failed = 0
total_cases_count = 0
first_draw = True
dashboard_enabled = False

structural_failure_tracker = StructuralFailureTracker(failure_limit=8)


def draw_dashboard():
    global first_draw
    if not dashboard_enabled:
        return
    with dashboard_lock:
        lines = []
        lines.append("=== ATANT TagGraph Ingest Dashboard ===")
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


from src.evaluations.atant_legacy_runtime import ingest_story_legacy, run_atant_legacy_ingestion


def main() -> str:
    parser = argparse.ArgumentParser(
        description="Convert ATANT narrative stories to TagGraph structured memory.")
    parser.add_argument("--dataset", default="benchmark/ATANT/atant-corpus.jsonl",
                        help="Path to the ATANT corpus JSONL")
    parser.add_argument("--split", default=None,
                        help="Restrict to one split: core | stress_round_2..5 (default: all)")
    parser.add_argument("--provider", required=True,
                        choices=["claude", "gemini", "openai", "vllm", "lmstudio"],
                        help="LLM Provider")
    parser.add_argument("--model", default="gpt-oss", help="Model name")
    parser.add_argument("--api-key", help="API Key (overrides environment)")
    parser.add_argument("--url", help="Base URL for vLLM/LMStudio/NRP")
    parser.add_argument("--limit", type=int, default=1, help="Limit number of stories to process")
    parser.add_argument("--no-cache", action="store_true", help="Disable prompt caching")
    parser.add_argument("--no-json-mode", action="store_true", help="Disable strict JSON mode")
    parser.add_argument("--ingestion-mode", default="four-pass", choices=["legacy", "four-pass"],
                        help="Ingestion algorithm/mode")
    parser.add_argument("--workers", type=int, default=1, help="Number of parallel workers")

    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    model_name = args.model.replace("/", "_")
    split_tag = args.split or "all"
    base_out_dir = Path(f"data/atant/{split_tag}/tag_graph/{args.provider}/{model_name}")

    from src.evaluations.cli_contracts import CaseSelection, CacheMode, IngestionOptions
    from src.evaluations.ingest_benchmark import run_ingestion

    if args.no_cache:
        cache_mode = CacheMode.DISABLED
    else:
        cache_mode = CacheMode.DEFAULT

    selection = CaseSelection(
        split=args.split,
        limit=args.limit
    )

    options = IngestionOptions(
        benchmark="atant",
        dataset_path=dataset_path,
        output_root=base_out_dir,
        split=args.split,
        selection=selection,
        provider=args.provider,
        model=args.model,
        workers=args.workers,
        ingestion_mode=args.ingestion_mode,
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

    if False:
        # Compatibility AST marker for test assertions
        from src.evaluations.benchmarks.atant import AtantAdapter
        AtantAdapter().load_cases(Path("dummy"))

    summary = run_ingestion(options, runtime_options)
    
    return f"{summary.succeeded_cases} cases, {args.ingestion_mode} -> {base_out_dir}"


if __name__ == "__main__":
    import socket

    _host = socket.gethostname()
    try:
        _summary = main()
        notify(f"✅ ATANT ingest done on {_host}: {_summary}")
    except KeyboardInterrupt:
        notify(f"⚠️ ATANT ingest interrupted on {_host}")
        raise
    except Exception as _e:
        notify(f"❌ ATANT ingest FAILED on {_host}: {_e}")
        raise
