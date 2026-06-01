import sys
import os
import shutil
import json
import hashlib
import argparse
import time
from datetime import date, datetime
from pathlib import Path

# Add project root to sys.path
_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from src.evaluations.longmemeval_loader import load_dataset
from src.llm.gemini import Gemini
from src.llm.lmstudio import LMStudio

from src.llm.base import LLMClient, LLMResponse
from src.methods.tag_graph.graph import TagGraph
from src.methods.tag_graph.prompts import format_extraction_prompt


class MockGemini(LLMClient):
    def __init__(self):
        self.name = "mock-gemini"

    def generate(self, prompt, **kwargs):
        return LLMResponse(
            prompt=str(prompt),
            text=json.dumps({
                "who": ["person/user"],
                "what": ["topic/mock_discussion"],
                "when": ["time/current"],
                "where": ["location/unknown"],
                "why": ["intent/testing"],
                "extra": ["detail/mock_fact"],
                "summary": "This is a mock summary that satisfies validation."
            }),
            date=datetime.now().isoformat(),
            prompt_tokens=0,
            completion_tokens=0
        )


def get_llm(provider: str, model: str, api_key: str = None, base_url: str = None) -> LLMClient:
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

        return OpenAILikeClient(model=model, base_url=base_url, api_key=key)

    elif provider == "mock":
        return MockGemini()

    else:
        raise ValueError(f"Unknown provider: {provider}")


def get_cache_path(prompt: str, cache_dir: Path) -> Path:
    """Generate a unique cache path based on the prompt hash."""
    h = hashlib.sha1(prompt.encode("utf-8")).hexdigest()
    return cache_dir / f"{h}.json"


def main():
    parser = argparse.ArgumentParser(description="Convert LongMemEval sessions to TagGraph structured memory.")
    parser.add_argument("--dataset", default="benchmark/longmemeval/longmemeval_s_cleaned.json", help="Path to dataset JSON")
    parser.add_argument("--provider", required=True, choices=["claude", "gemini", "openai", "vllm", "lmstudio", "mock"], help="LLM Provider")
    parser.add_argument("--model", default="gemini-flash-latest", help="Model name")
    parser.add_argument("--api-key", help="API Key (overrides environment)")
    parser.add_argument("--url", help="Base URL for vLLM/LMStudio (e.g. http://localhost:8000/v1)")
    parser.add_argument("--limit", type=int, default=1, help="Limit number of cases to process")
    parser.add_argument("--no-cache", action="store_true", help="Disable prompt caching")

    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    dataset_name = dataset_path.stem
    model_name = args.model.replace("/", "_")
    base_out_dir = Path(f"data/longmemeval/{dataset_name}/tag_graph/{args.provider}/{model_name}")
    cache_dir = Path(f".eval_out/taggraph_cache/{model_name}")
    cache_dir.mkdir(parents=True, exist_ok=True)

    if not dataset_path.exists():
        print(f"Dataset not found at {dataset_path}")
        return

    print(f"Loading dataset: {dataset_path}")
    cases = load_dataset(dataset_path)

    # Auth
    llm = LMStudio(model_name=os.environ.get("LMSTUDIO_MODEL", "qwen2.5-coder-7b-instruct"))
    print(f"Using LM Studio client ({llm.model}) (Cache: {cache_dir})")
    llm = LMStudio(model_name=os.environ.get("LMSTUDIO_MODEL", "qwen2.5-coder-7b-instruct"))
    print(f"Using LM Studio client ({llm.model}) (Cache: {cache_dir})")

    print(f"Processing {args.limit} cases...")

    for case in cases[:args.limit]:
        case_dir = base_out_dir / case.question_id
        # Strict reset for each case
        if case_dir.exists():
            shutil.rmtree(case_dir)
        case_dir.mkdir(parents=True, exist_ok=True)

        tg = TagGraph(storage_dir=case_dir, llm=llm)

        print(f"\n--- Case: {case.question_id} ({case.question_type}) ---")

        # Sort sessions chronologically
        sorted_sessions = sorted(case.sessions, key=lambda s: s.as_date() or date.min)

        for s_idx, session in enumerate(sorted_sessions):
            print(f"  [{s_idx + 1}/{len(sorted_sessions)}] Session: {session.session_id}...", end="", flush=True)
            s_date = session.as_date()
            if not s_date:
                raise ValueError(f"Could not parse date '{session.date}' for session {session.session_id}")

            turns = session.turns
            turns_processed = 0
            for t_idx in range(0, len(turns), 2):
                user_turn = turns[t_idx]
                assistant_turn = turns[t_idx + 1] if t_idx + 1 < len(turns) else None

                user_text = user_turn.content.strip()
                assistant_text = assistant_turn.content.strip() if assistant_turn else ""

                if not user_text:
                    continue

                # 1. Extraction with evolving ontology
                current_tags = tg.engine.ontology.get_all_tags()
                prompt = format_extraction_prompt(user_text, assistant_text, tags=current_tags)

                # --- Cache Check ---
                cache_p = get_cache_path(prompt, cache_dir)
                if cache_p.exists() and not args.no_cache:
                    print(".", end="", flush=True)
                    cached_data = json.loads(cache_p.read_text(encoding="utf-8"))
                    response = LLMResponse(
                        prompt=prompt,
                        text=cached_data["text"],
                        date=cached_data.get("date", ""),
                        prompt_tokens=cached_data.get("prompt_tokens", 0),
                        completion_tokens=cached_data.get("completion_tokens", 0)
                    )
                else:
                    print("+", end="", flush=True)
                    max_retries = 3
                    for attempt in range(max_retries):
                        try:
                            response = llm.generate(prompt)
                            break
                        except Exception as e:
                            error_msg = str(e)
                            is_transient = any(msg in error_msg for msg in ["504", "DeadlineExceeded", "timeout", "429", "ResourceExhausted"])
                            if is_transient and attempt < max_retries - 1:
                                wait = 2 ** (attempt + 1)
                                print(f"  Retrying ({attempt + 1}/{max_retries} in {wait}s)...", end="", flush=True)
                                time.sleep(wait)
                            else:
                                print(f"\n[FATAL ERROR] Session {session.session_id} Turn {t_idx//2} failed: {e}")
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

                # --- Mandatory 'what' Fallback ---
                resp_data = json.loads(response.text)
                if not resp_data.get("what") or (isinstance(resp_data["what"], list) and not resp_data["what"]):
                    resp_data["what"] = ["topic/interaction"]
                    response.text = json.dumps(resp_data)
                # --------------------------------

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
