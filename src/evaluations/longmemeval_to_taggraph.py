import sys
import os
import shutil
import json
import hashlib
from datetime import date, datetime
from pathlib import Path

# Add project root to sys.path
_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from src.evaluations.longmemeval_loader import load_dataset
from src.llm.gemini import Gemini
from src.llm.base import LLMClient, LLMResponse
from src.methods.tag_graph.graph import TagGraph
from src.methods.tag_graph.prompts import format_extraction_prompt, format_response


class MockGemini(LLMClient):
    def __init__(self):
        self.name = "mock-gemini"

    def generate(self, prompt, **kwargs):
        return LLMResponse(
            prompt=prompt,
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


def get_cache_path(prompt: str, cache_dir: Path) -> Path:
    """Generate a unique cache path based on the prompt hash."""
    h = hashlib.sha1(prompt.encode("utf-8")).hexdigest()
    return cache_dir / f"{h}.json"


def main(dataset_path: str = "benchmark/longmemeval/longmemeval_s_cleaned.json", limit_cases: int = 1):
    dataset_name = Path(dataset_path).stem
    base_out_dir = Path(f"data/longmemeval/{dataset_name}/tag_graph")
    cache_dir = Path(".eval_out/taggraph_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)

    if not Path(dataset_path).exists():
        print(f"Dataset not found at {dataset_path}")
        return

    print(f"Loading dataset: {dataset_path}")
    cases = load_dataset(dataset_path)

    # Auth
    api_key = os.environ.get("GEMINI_API_KEY")
    llm = Gemini(api_key=api_key) if api_key else MockGemini()
    if isinstance(llm, MockGemini):
        print("GEMINI_API_KEY not found. Using MockGemini.")
    else:
        print(f"Using real Gemini client (Cache: {cache_dir})")

    print(f"Processing {limit_cases} cases...")

    for case in cases[:limit_cases]:
        case_dir = base_out_dir / case.question_id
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
                # ... (inside turn loop)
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
                if cache_p.exists():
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
                    response = llm.generate(prompt)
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
