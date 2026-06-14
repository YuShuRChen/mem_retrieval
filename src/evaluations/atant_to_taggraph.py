"""Convert ATANT narrative stories into TagGraph structured memory.

Sibling of ``longmemeval_to_taggraph.py``, for the ATANT corpus
(``benchmark/ATANT``). The TagGraph build path is identical (5W extraction with
an evolving ontology, prompt-hash caching, self-healing, retry-on-bad-JSON), so
this script reuses ``get_llm`` / ``get_cache_path`` / ``TRANSIENT_ERRORS`` from
the LongMemEval converter. Only the *input shape* differs.

ATANT vs LongMemEval differences handled here
---------------------------------------------
* **One row = one STORY** (not a case with sessions). A story's ``batches`` are
  the chronological interaction log.
* **Batches are USER-ONLY** — there is no assistant turn, so ``assistant_text``
  is always ``""``. Extraction sees only the user utterance.
* **Relative time** ("Monday 9:00 AM", "Week 2 Tuesday ...") is synthesized into
  per-story absolute dates (anchored at a Monday) so TagGraph can date and order
  notes the same way it does for LongMemEval's ISO session dates.
* **Splits** (``core`` / ``stress_round_2..5``) are selectable via ``--split``.

Output layout mirrors the LongMemEval converter:
    data/atant/<split>/tag_graph/<provider>/<model>/<NNN_story-slug>/*.md

Usage
-----
    python3 -m src.evaluations.atant_to_taggraph \
        --provider openai --model gpt-oss --split core --limit 1
"""
from __future__ import annotations

import sys
import os
import re
import json
import time
import argparse
from pathlib import Path
from datetime import date, timedelta

# Add project root to sys.path
_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

# Reuse the LongMemEval converter's LLM factory, prompt-cache helper, and the
# per-provider transient-error table. Importing it also runs its .env loader.
from src.evaluations.longmemeval_to_taggraph import get_llm, get_cache_path, TRANSIENT_ERRORS

from src.llm.base import LLMResponse
from src.methods.tag_graph.graph import TagGraph
from src.methods.tag_graph.prompts import extract_json, format_extraction_prompt


# --------------------------------------------------------------------------
# Relative-time -> absolute-date synthesis
# --------------------------------------------------------------------------
# ATANT times are relative and inconsistent across splits: "Monday 9:00 AM",
# "Week 2 Tuesday 10:00 AM", "Day 3", "Next Friday 8:00 PM", "Third week Monday".
# We don't need calendar-accurate dates — batches are already in chronological
# order — only sensible *distinct, non-regressing* dates so that same-day batches
# group onto one date (matching how LongMemEval groups a session's turns).

_BASE = date(2026, 1, 5)  # a Monday — week/weekday offsets are added to this
_WEEKDAY = {
    "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
    "friday": 4, "saturday": 5, "sunday": 6,
}


def parse_atant_offset(time_str: str):
    """Best-effort relative-time -> day offset from the Monday anchor.

    Returns an int offset, or ``None`` when nothing parses (caller then reuses
    the previous batch's day so chronology never regresses).
    """
    t = (time_str or "").lower()

    # Week component: explicit "week N", or ordinal-week / "next" phrasing.
    week = 0
    m = re.search(r"week\s*(\d+)", t)
    if m:
        week = (int(m.group(1)) - 1) * 7
    elif "fifth" in t:
        week = 28
    elif "fourth" in t:
        week = 21
    elif "third" in t:
        week = 14
    elif "second" in t or "next" in t:
        week = 7

    # "Day N" (only when not already a week-qualified string).
    m = re.search(r"\bday\s*(\d+)", t)
    if m and "week" not in t:
        return int(m.group(1)) - 1

    # Weekday name within the (possibly offset) week.
    for name, idx in _WEEKDAY.items():
        if name in t:
            return week + idx

    return week if week else None


def slug(name: str, maxlen: int = 40) -> str:
    """Filesystem-safe slug for a story title."""
    s = re.sub(r"[^a-z0-9]+", "_", (name or "").lower()).strip("_")
    return (s[:maxlen] or "story").rstrip("_")


def load_stories(dataset_path: Path, split: str | None):
    """Load ATANT stories from the combined corpus JSONL (one story per line)."""
    stories = []
    for line in dataset_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        stories.append(json.loads(line))
    if split:
        stories = [s for s in stories if s.get("split") == split]
    return stories


def main():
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

    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        print(f"Dataset not found at {dataset_path}")
        return

    print(f"Loading ATANT corpus: {dataset_path}")
    stories = load_stories(dataset_path, args.split)
    if not stories:
        print(f"No stories found (split={args.split!r}).")
        return

    model_name = args.model.replace("/", "_")
    split_tag = args.split or "all"
    base_out_dir = Path(f"data/atant/{split_tag}/tag_graph/{args.provider}/{model_name}")

    # Auth

    llm = get_llm(args.provider, args.model, api_key=args.api_key, base_url=args.url, json_mode=not args.no_json_mode)
    print(f"Using {args.provider} client ({args.model}) | split={split_tag} | "
          f"{len(stories)} stories available | JSON Mode: {not args.no_json_mode}")
    
    total_stories = len(stories[:args.limit])
    print(f"Processing {total_stories} stories...")

    provider_errors = TRANSIENT_ERRORS.get(args.provider, [])

    for i, story in enumerate(stories[:args.limit]):

        sid = story.get("story_id", 0)
        case_dir = base_out_dir / f"{sid:03d}_{slug(story.get('story_name'))}"
        case_dir.mkdir(parents=True, exist_ok=True)


        print(f"\n--- Story {i+1}/{total_stories}: {sid} {story.get('story_name')} "
              f"({story.get('category')}) ---")
        tg = TagGraph(storage_dir=case_dir, llm=llm)


        batches = story.get("batches", [])
        day_counters = {}          # per-date turn counter (mirrors LongMemEval)
        last_off = 0               # monotonic day offset so dates never regress
        turns_processed = 0


        for b_idx, b in enumerate(batches):
            batch_time = b.get("time", "Unknown Time")
            batch_num = b.get("batch", b_idx + 1)
            print(f"  [{b_idx + 1}/{len(batches)}] Batch {batch_num} ({batch_time}): ", end="", flush=True)

            user_text = (b.get("user_input") or "").strip()
            if not user_text:
                print("skipped (empty)")
                continue

            # ---- synthesize an absolute, non-regressing date for this batch ----
            off = parse_atant_offset(batch_time)

            if off is None:
                off = last_off
            off = max(off, last_off)
            last_off = off
            file_date = _BASE + timedelta(days=off)
            date_str = file_date.isoformat()

            # ---- resume: skip a batch whose note already exists on disk ----
            day_counters[date_str] = day_counters.get(date_str, 0) + 1
            turn_num = day_counters[date_str]
            prefix = f"{date_str}-{turn_num:03d}-"
            if list(case_dir.glob(f"{prefix}*.md")):

                print(". (cached)")

                turns_processed += 1
                continue

            # ATANT batches are user-only — no assistant text to extract from.
            assistant_text = ""

            # 1. Extraction with evolving ontology
            current_tags = tg.engine.ontology.get_all_tags()
            prompt = format_extraction_prompt(user_text, assistant_text, tags=current_tags)

            # --- Cache check with self-healing (identical to LongMemEval path) ---
            cache_p = get_cache_path(prompt, case_dir)
            response = None
            if cache_p.exists() and not args.no_cache:
                try:
                    cached_data = json.loads(cache_p.read_text(encoding="utf-8"))
                    extract_json(cached_data["text"])  # validate the cached JSON
                    response = LLMResponse(
                        prompt=prompt,
                        text=cached_data["text"],
                        date=cached_data.get("date", ""),
                        prompt_tokens=cached_data.get("prompt_tokens", 0),
                        completion_tokens=cached_data.get("completion_tokens", 0),
                    )
                    print(".", end="", flush=True)
                except Exception:
                    print(f" (Healing cache: {cache_p.name[:8]})", end="", flush=True)
                    cache_p.unlink(missing_ok=True)

            if response is None:
                print("+", end="", flush=True)
                max_retries = 5
                temp = 0.0
                gen_max_tokens = 8192  # tag-extraction output can be large
                for attempt in range(max_retries):
                    try:
                        response = llm.generate(prompt, temperature=temp, max_tokens=gen_max_tokens)
                        
                        try:
                            resp_dict = extract_json(response.text)
                        except (json.JSONDecodeError, ValueError) as e:
                            print(f"\n[DEBUG] Raw response failed parsing: {response.text[:200]}...")
                            raise e

                        if not resp_dict.get("what"):
                            resp_dict["what"] = ["topic/interaction"]
                            response.text = json.dumps(resp_dict)
                        break
                    except Exception as e:
                        err_str = str(e).lower()
                        is_json_error = isinstance(e, (json.JSONDecodeError, ValueError))
                        is_transient = any(m in err_str for m in provider_errors) or is_json_error
                        
                        if is_json_error:
                            temp += 0.3
                            gen_max_tokens = min(gen_max_tokens * 2, 32768)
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
                            failure_log = case_dir / f"failure_batch_{batch_num}.log"
                            with open(failure_log, "w", encoding="utf-8") as f:
                                f.write(f"=== FAILED BATCH {batch_num} ===\n")
                                f.write(f"Error: {e}\n\n")
                                f.write("--- PROMPT ---\n")
                                f.write(prompt)
                                f.write("\n\n--- RESPONSE ---\n")
                                f.write(response.text if response else "NO RESPONSE")

                            print(f"\n[FATAL] Story {sid} batch {batch_num} failed: {e}")
                            print(f"Details saved to: {failure_log}")
                            raise e

                if not args.no_cache:
                    with open(cache_p, "w", encoding="utf-8") as f:
                        json.dump({
                            "text": response.text,
                            "date": response.date,
                            "prompt_tokens": response.prompt_tokens,
                            "completion_tokens": response.completion_tokens,
                        }, f, indent=2)

            conversation_text = f"### User\n{user_text}"

            tg.remember({
                "prompt": conversation_text,
                "response": response.text,
                "file_date": file_date,
            })
            turns_processed += 1
            print(" saved.")

        print(f"  Final ontology size: {len(tg.engine.ontology.get_all_tags())} tags.")

    print(f"\nDone. Exported stories to {base_out_dir}")


if __name__ == "__main__":
    main()
