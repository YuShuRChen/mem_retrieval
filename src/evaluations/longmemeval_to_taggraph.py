import sys
import os
import json
import hashlib
import argparse
import time
from pathlib import Path

# Add project root to sys.path
_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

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

        return OpenAILikeClient(model=model, base_url=base_url, api_key=key, json_mode=json_mode)

    else:
        raise ValueError(f"Unknown provider: {provider}")


def get_cache_path(prompt: str, cache_dir: Path) -> Path:
    """Generate a unique cache path based on the prompt hash."""
    h = hashlib.sha1(prompt.encode("utf-8")).hexdigest()
    return cache_dir / f"{h}.json"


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

    # Auth
    llm = get_llm(args.provider, args.model, api_key=args.api_key, base_url=args.url, json_mode=not args.no_json_mode)
    print(f"Using {args.provider.upper()} ({args.model}) | JSON Mode: {not args.no_json_mode}")

    print(f"Processing {args.limit} cases...")

    total_cases = len(cases[:args.limit])
    for i, case in enumerate(cases[:args.limit]):
        case_dir = base_out_dir / case.question_id
        case_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n--- Case {i+1}/{total_cases}: {case.question_id} ({case.question_type}) ---")
        tg = TagGraph(storage_dir=case_dir, llm=llm)

        # Sort sessions by full datetime to ensure perfect chronological order
        sorted_sessions = sorted(case.sessions, key=lambda s: s.as_datetime())

        # Tracks the next available turn index for each specific date
        day_counters = {}

        for s_idx, session in enumerate(sorted_sessions):
            print(f"  [{s_idx + 1}/{len(sorted_sessions)}] Session {session.session_id}: ", end="", flush=True)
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
                    print(".", end="", flush=True)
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
                if cache_p.exists() and not args.no_cache:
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
                        print(".", end="", flush=True)
                    except Exception:
                        print(f" (Healing cache: {cache_p.name[:8]})", end="", flush=True)
                        cache_p.unlink(missing_ok=True)
                        # response remains None, triggering live call below

                if response is None:
                    print("+", end="", flush=True)
                    # Get the specific list for our current provider
                    provider_errors = TRANSIENT_ERRORS.get(args.provider, [])

                    max_retries = 5
                    temp = 0.0
                    gen_max_tokens = 2048
                    for attempt in range(max_retries):
                        try:
                            response = llm.generate(prompt, temperature=temp, max_tokens=gen_max_tokens)
                            
                            # 2. Immediate Validation (New: Retries on bad formatting!)
                            try:
                                resp_dict = extract_json(response.text)
                            except (json.JSONDecodeError, ValueError) as e:
                                print(f"\n[DEBUG] Raw response failed parsing: {response.text[:200]}...")
                                raise e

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
                                gen_max_tokens = min(gen_max_tokens * 2, 8192)
                                e_p = "J"
                            elif is_transient:
                                e_p = "T"
                            else:
                                e_p = "E"
                            
                            if (is_transient or is_json_error) and attempt < max_retries - 1:
                                wait = 2 ** (attempt + 1)
                                print(f"(R_{e_p}{attempt + 1})", end="", flush=True)
                                time.sleep(wait)
                            else:
                                failure_log = case_dir / f"failure_turn_{turn_num}.log"
                                with open(failure_log, "w", encoding="utf-8") as f:
                                    f.write(f"=== FAILED TURN {turn_num} ===\n")
                                    f.write(f"Error: {e}\n\n")
                                    f.write("--- PROMPT ---\n")
                                    f.write(prompt)
                                    f.write("\n\n--- RESPONSE ---\n")
                                    f.write(response.text if response else "NO RESPONSE")
                                
                                print(f"\n[FATAL] Turn {turn_num} in session {session.session_id} failed: {e}")
                                print(f"Details saved to: {failure_log}")
                                raise e

                    if not args.no_cache:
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

            print(f" {turns_processed} turns saved.")

        print(f"  Final ontology size: {len(tg.engine.ontology.get_all_tags())} tags.")

    print(f"\nDone. Exported cases to {base_out_dir}")


if __name__ == "__main__":
    main()
