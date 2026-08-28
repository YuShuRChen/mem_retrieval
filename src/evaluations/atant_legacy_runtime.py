"""Legacy ATANT single-pass ingestion retained for result reproducibility."""

import time
import json
from datetime import timedelta
from pathlib import Path
from typing import Any, List, Optional

from src.llm.base import LLMResponse
from src.methods.tag_graph.graph import TagGraph
from src.methods.tag_graph.prompts import extract_json, format_extraction_prompt
from src.llm.factory import get_llm
from src.evaluations.ingestion.output import (
    IngestionCaseWork,
    IngestionOutput,
    IngestionSessionWork,
    IngestionWorkPlan,
    NullIngestionOutput,
)

def get_cache_path(prompt: str, cache_dir: Path) -> Path:
    from src.evaluations.ingestion.cache import CasePromptCache
    return CasePromptCache(cache_dir).path_for(prompt)
def load_stories(dataset_path: Path, split: Optional[str] = None) -> list[dict]:
    """Compatibility helper to load raw story dicts from dataset path."""
    from src.evaluations.benchmarks.atant import _load_records
    records = _load_records(dataset_path)
    stories = [rec for _, rec in records]
    if split:
        stories = [s for s in stories if s.get("split") == split]
    return stories


from src.evaluations.benchmarks.atant import _BASE, parse_atant_offset, slug
from src.evaluations.benchmarking.runtime_contracts import CaseRunSummary


def ingest_story_legacy(
    story: dict,
    case_dir: Path,
    llm: Any,
    provider_errors: List[str],
    args: Any,
    output: IngestionOutput | None = None,
) -> None:
    """The legacy single-pass story extraction loop."""
    output = output or NullIngestionOutput()
    tg = TagGraph(
        storage_dir=case_dir,
        llm=llm,
        info_fn=output.detail,
        warning_fn=output.warning,
    )

    batches = story.get("batches", [])
    case_id = str(story.get("story_id", 0))
    day_counters = {}          # per-date turn counter (mirrors LongMemEval)
    last_off = 0               # monotonic nondecreasing day offset so dates never regress
    turns_processed = 0

    for b_idx, b in enumerate(batches):
        batch_time = b.get("time", "Unknown Time")
        batch_num = b.get("batch", b_idx + 1)
        batch_prefix = (
            f"  [{b_idx + 1}/{len(batches)}] Batch "
            f"{batch_num} ({batch_time}):"
        )

        user_text = (b.get("user_input") or "").strip()
        if not user_text:
            output.detail(f"{batch_prefix} skipped (empty)")
            output.turn_completed(
                case_id=case_id,
                interaction_id=f"batch-{b_idx}",
            )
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
            output.detail(f"{batch_prefix} cached.")
            turns_processed += 1
            output.turn_completed(
                case_id=case_id,
                interaction_id=f"batch-{b_idx}",
            )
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
                output.detail(f"{batch_prefix} cache hit.")
            except Exception:
                output.warning(
                    f"Healing cache entry {cache_p.name[:8]} for "
                    f"story {story.get('story_id')} batch {batch_num}."
                )
                cache_p.unlink(missing_ok=True)

        if response is None:
            output.detail(f"{batch_prefix} generating.")
            max_retries = 5
            temp = 0.0
            gen_max_tokens = 8192  # tag-extraction output can be large
            for attempt in range(max_retries):
                try:
                    response = llm.generate(prompt, temperature=temp, max_tokens=gen_max_tokens)
                    
                    try:
                        resp_dict = extract_json(response.text)
                    except (json.JSONDecodeError, ValueError) as e:
                        output.warning(
                            "Raw response failed parsing: "
                            f"{response.text[:200]}..."
                        )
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
                        output.detail(
                            f"{batch_prefix} retry R_{e_p}{attempt + 1}."
                        )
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

                        output.error(
                            f"[FATAL] Story {story.get('story_id')} batch "
                            f"{batch_num} failed: {e}"
                        )
                        output.info(f"Details saved to: {failure_log}")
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
        output.detail(f"{batch_prefix} saved.")
        output.turn_completed(
            case_id=case_id,
            interaction_id=f"batch-{b_idx}",
        )

    output.detail(
        "  Final ontology size: "
        f"{len(tg.engine.ontology.get_all_tags())} tags."
    )


def run_atant_legacy_ingestion(
    *,
    dataset_path: Path,
    base_out_dir: Path,
    split: Optional[str],
    limit: Optional[int],
    provider: str,
    model: str,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    no_cache: bool = False,
    no_json_mode: bool = False,
    output: IngestionOutput | None = None,
) -> CaseRunSummary:
    """Orchestrates ATANT legacy single-pass ingestion."""
    output = output or NullIngestionOutput()
    llm = get_llm(provider, model, api_key=api_key, base_url=base_url, json_mode=not no_json_mode)
    provider_errors = []
    
    stories = load_stories(dataset_path, split)
    if not stories:
        raise ValueError(
            "No benchmark cases matched the requested selection for benchmark 'atant'."
        )
        
    stories_to_run = stories[:limit] if limit is not None else stories
    if not stories_to_run:
        raise ValueError(
            "No benchmark cases matched the requested selection for benchmark 'atant'."
        )
    total_stories = len(stories_to_run)
    output.run_started(
        benchmark="atant",
        total_cases=total_stories,
        workers=1,
        work_plan=IngestionWorkPlan(
            cases=tuple(
                IngestionCaseWork(
                    case_id=str(story.get("story_id", 0)),
                    sessions=(
                        IngestionSessionWork(
                            interaction_ids=tuple(
                                f"batch-{batch_index}"
                                for batch_index, _batch in enumerate(
                                    story.get("batches", [])
                                )
                            )
                        ),
                    ),
                )
                for story in stories_to_run
            )
        ),
    )

    class FakeArgs:
        def __init__(self, no_cache_val):
            self.no_cache = no_cache_val
    fake_args = FakeArgs(no_cache)

    success_count = 0
    failed_count = 0
    for i, story in enumerate(stories_to_run):
        sid = story.get("story_id", 0)
        case_dir = base_out_dir / f"{sid:03d}_{slug(story.get('story_name'))}"
        case_dir.mkdir(parents=True, exist_ok=True)
        output.detail(
            f"--- Story {i+1}/{total_stories}: {sid} "
            f"{story.get('story_name')} ({story.get('category')}) ---"
        )
        try:
            ingest_story_legacy(
                story,
                case_dir,
                llm,
                provider_errors,
                fake_args,
                output,
            )
            success_count += 1
            output.case_completed(
                completed=i + 1,
                total=total_stories,
                case_id=str(sid),
                turns=len(story.get("batches", [])),
                tags=0,
            )
        except Exception as e:
            failed_count += 1
            output.case_failed(
                case_id=str(sid),
                error=e,
                include_traceback=True,
            )
            raise e
            
    from src.evaluations.benchmarking.runtime_contracts import LegacyCaseRunSummary, canonicalize_case_run_summary
    return canonicalize_case_run_summary(
        LegacyCaseRunSummary(
            processed_count=success_count + failed_count,
            success_count=success_count,
            failed_count=failed_count
        )
    )
