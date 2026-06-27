import sys
import os
import json
import hashlib
import argparse
import time
import subprocess
from pathlib import Path
from typing import Dict

# Add project root to sys.path
_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))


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
from src.llm.gemini import Gemini
# from src.llm.lmstudio import LMStudio

from src.llm.base import LLMClient, LLMResponse
from src.methods.tag_graph.graph import TagGraph
from src.methods.tag_graph.prompts import extract_json, format_extraction_prompt

# Mapping of providers to strings that indicate transient errors (worthy of retry)
TRANSIENT_ERRORS = {
    "gemini": ["504", "deadlineexceeded", "resourceexhausted", "429", "rate", "timeout"],
    "openai": ["429", "504", "ratelimit", "timeout", "connection"],
    "vllm": ["504", "timeout", "connection", "rate"],
    "lmstudio": ["504", "timeout", "connection"],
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

        return OpenAILikeClient(model=model, base_url=base_url, api_key=key, json_mode=json_mode)

    else:
        raise ValueError(f"Unknown provider: {provider}")


# Best-effort iMessage notifier. Calls ./alert.sh (sends via Messages.app when
# $ALERT_TO is set). Swallows every error so a notification problem can never
# take down a long ingest run.
_ALERT_SH = _REPO / "alert.sh"


def notify(message: str) -> None:
    if not _ALERT_SH.exists():
        return
    try:
        subprocess.run(["bash", str(_ALERT_SH), message],
                       timeout=30, check=False, capture_output=True)
    except Exception:
        pass


def get_cache_path(prompt: str, cache_dir: Path) -> Path:
    """Generate a unique cache path based on the prompt hash."""
    h = hashlib.sha1(prompt.encode("utf-8")).hexdigest()
    return cache_dir / f"{h}.json"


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


def process_one_case(case, base_out_dir: Path, llm, provider: str,
                     no_cache: bool = False, verbose: bool = True) -> dict:
    """Ingest one LongMemEval case into its own TagGraph store.

    A case is fully self-contained — its own ``case_dir`` and its own evolving
    ontology — so cases can be processed in parallel with no shared mutable
    state. Turns *within* a case stay sequential because each turn's extraction
    prompt depends on the ontology produced by the previous turn.

    ``verbose`` controls inline progress printing. Run the thread pool with
    verbose=False so concurrent cases don't interleave into garbled output;
    the pool prints one tidy line per finished case instead.
    """

    def log(msg: str, end: str = "\n"):
        if verbose:
            print(msg, end=end, flush=True)

    case_dir = base_out_dir / case.question_id
    case_dir.mkdir(parents=True, exist_ok=True)

    tg = TagGraph(storage_dir=case_dir, llm=llm)
    provider_errors = TRANSIENT_ERRORS.get(provider, [])

    log(f"\n--- Case: {case.question_id} ({case.question_type}) ---")

    # Sort sessions by full datetime to ensure perfect chronological order
    sorted_sessions = sorted(case.sessions, key=lambda s: s.as_datetime())

    # Tracks the next available turn index for each specific date
    day_counters = {}
    total_turns = 0

    for s_idx, session in enumerate(sorted_sessions):
        log(f"  [{s_idx + 1}/{len(sorted_sessions)}] Session {session.session_id}: ", end="")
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

            # Check if this turn already exists on disk
            prefix = f"{s_date_str}-{turn_num:03d}-"
            if list(case_dir.glob(f"{prefix}*.md")):
                log(".", end="")
                turns_processed += 1
                continue

            user_turn = turns[t_idx]
            assistant_turn = turns[t_idx + 1] if t_idx + 1 < len(turns) else None
            user_text = user_turn.content.strip()
            assistant_text = assistant_turn.content.strip() if assistant_turn else ""

            if not user_text:
                continue

            # 1. Extraction with evolving ontology
            current_tags = tg.engine.ontology.get_all_tags()
            prompt = format_extraction_prompt(user_text, assistant_text, tags=current_tags)

            # --- Cache Check with Self-Healing ---
            cache_p = get_cache_path(prompt, case_dir)
            response = None
            if cache_p.exists() and not no_cache:
                try:
                    cached_data = json.loads(cache_p.read_text(encoding="utf-8"))
                    # Validate the internal JSON content
                    extract_json(cached_data["text"])
                    response = LLMResponse(
                        prompt=prompt,
                        text=cached_data["text"],
                        date=cached_data.get("date", ""),
                        prompt_tokens=cached_data.get("prompt_tokens", 0),
                        completion_tokens=cached_data.get("completion_tokens", 0)
                    )
                    log(".", end="")
                except Exception:
                    log(f" (Healing cache: {cache_p.name[:8]})", end="")
                    cache_p.unlink(missing_ok=True)
                    # response remains None, triggering live call below

            if response is None:
                log("+", end="")
                max_retries = 3
                temp = 0.0
                gen_max_tokens = 8192  # large headroom; tag extraction output can be big
                for attempt in range(max_retries):
                    try:
                        response = llm.generate(prompt, temperature=temp, max_tokens=gen_max_tokens)

                        # 2. Immediate Validation (New: Retries on bad formatting!)
                        resp_dict = extract_json(response.text)

                        # 3. Mandatory 'what' Fallback (Ensures TagGraph validation passes)
                        if not resp_dict.get("what"):
                            resp_dict["what"] = ["topic/interaction"]
                            response.text = json.dumps(resp_dict)

                        break
                    except Exception as e:
                        err_str = str(e).lower()
                        # Treat JSON errors as transient to trigger a retry
                        is_json_error = isinstance(e, (json.JSONDecodeError, ValueError))
                        is_transient = any(msg in err_str for msg in provider_errors) or is_json_error
                        if is_json_error:
                            temp += 0.3
                            # Truncated output is a common cause of JSON errors here —
                            # give the next attempt more room instead of just reheating.
                            gen_max_tokens = min(gen_max_tokens * 2, 32768)
                        if is_transient and attempt < max_retries - 1:
                            wait = 2 ** (attempt + 1)
                            log(f"(R{attempt + 1})", end="")
                            time.sleep(wait)
                        else:
                            log(f"\n[FATAL] Turn {turn_num} in session {session.session_id} failed: {e}")
                            raise e

                if not no_cache:
                    with open(cache_p, "w", encoding="utf-8") as f:
                        json.dump({
                            "text": response.text,
                            "date": response.date,
                            "prompt_tokens": response.prompt_tokens,
                            "completion_tokens": response.completion_tokens
                        }, f, indent=2)
            # -------------------

            conversation_text = f"### User\n{user_text}"
            if assistant_text:
                conversation_text += f"\n\n---\n\n### Assistant\n{assistant_text}"

            tg.remember({
                "prompt": conversation_text,
                "response": response.text,
                "file_date": s_date
            })
            turns_processed += 1

        log(f" {turns_processed} turns saved.")
        total_turns += turns_processed

    onto_size = len(tg.engine.ontology.get_all_tags())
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
    parser.add_argument("--no-cache", action="store_true", help="Disable prompt caching")
    parser.add_argument("--no-json-mode", action="store_true", help="Disable strict JSON mode")
    parser.add_argument("--workers", type=int, default=1,
                        help="Number of cases to ingest in parallel (case-level concurrency). "
                             "Capped at 16 (NRP per-user limit). Turns within a case stay sequential.")

    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    dataset_name = dataset_path.stem
    model_name = args.model.replace("/", "_")
    base_out_dir = Path(f"data/longmemeval/{dataset_name}/tag_graph/{args.provider}/{model_name}")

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
    print(f"Processing {len(cases_to_run)} cases with {workers} worker(s)...")

    if workers == 1:
        # Sequential path keeps the detailed inline progress output.
        for case in cases_to_run:
            try:
                process_one_case(case, base_out_dir, llm, args.provider,
                                 no_cache=args.no_cache, verbose=True)
            except Exception as e:
                print(f"\n[CASE FAILED] {case.question_id}: {e}")
    else:
        # Concurrent path: one worker per case, verbose off to keep logs tidy.
        from concurrent.futures import ThreadPoolExecutor, as_completed
        total = len(cases_to_run)
        done = 0
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futures = {
                ex.submit(process_one_case, case, base_out_dir, llm, args.provider,
                          args.no_cache, False): case
                for case in cases_to_run
            }
            for fut in as_completed(futures):
                case = futures[fut]
                done += 1
                try:
                    r = fut.result()
                    print(f"[{done}/{total}] done  {r['question_id']}  "
                          f"({r['turns']} turns, {r['ontology']} tags)")
                except Exception as e:
                    # One bad case must not sink the batch.
                    print(f"[{done}/{total}] FAILED {case.question_id}: {e}")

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
