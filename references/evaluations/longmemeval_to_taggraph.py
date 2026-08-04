import sys
import os
import re
import json
import hashlib
import argparse
import time
import subprocess
from pathlib import Path
from typing import Dict, Tuple, Callable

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

# evaluations package moved to references/evaluations (not a package):
# import the sibling loader from this file's own directory.
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent))
from longmemeval_loader import load_dataset
from src.llm.gemini import Gemini
# from src.llm.lmstudio import LMStudio

from src.llm.base import LLMClient, LLMResponse
from src.methods.tag_graph.graph import TagGraph
from src.methods.tag_graph.prompts import (
    extract_json,
    format_user_concept_prompt,
    format_assistant_concept_prompt,
    format_concept_mapping_prompt,
    format_pruning_prompt
)

# Mapping of providers to strings that indicate transient errors (worthy of retry)
TRANSIENT_ERRORS = {
    "gemini": ["504", "deadlineexceeded", "resourceexhausted", "429", "rate", "timeout", "retryerror"],
    "openai": ["429", "504", "ratelimit", "timeout", "connection", "retryerror"],
    "vllm": ["504", "timeout", "connection", "rate", "retryerror"],
    "lmstudio": ["504", "timeout", "connection", "retryerror"],
}


def get_llm(provider: str, model: str, api_key: str = None, base_url: str = None, json_mode: bool = True,
            reasoning_effort: str = None) -> LLMClient:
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

        return OpenAILikeClient(model=model, base_url=base_url, api_key=key, json_mode=json_mode, timeout=300.0,
                                reasoning_effort=reasoning_effort)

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


def normalize_for_matching(text: str) -> str:
    """Normalize text turn and evidence by lowercasing, spacing, and quote/apostrophe straight-mapping."""
    t = text.casefold()
    t = re.sub(r"[\u201c\u201d]", '"', t)
    t = re.sub(r"[\u2018\u2019]", "'", t)
    t = t.replace("\u2026", "...")
    t = re.sub(r"\s+", " ", t)
    return t.strip()


def check_evidence_in_source(evidence: str, source_text: str) -> bool:
    """Check if evidence text is in source_text, supporting chronological split matches for ellipsis."""
    ev_norm = normalize_for_matching(evidence)
    src_norm = normalize_for_matching(source_text)
    
    if ev_norm in src_norm:
        return True
        
    parts = [p.strip() for p in re.split(r'\.{2,}', ev_norm) if p.strip()]
    if not parts:
        return False
        
    curr_idx = 0
    for part in parts:
        idx = src_norm.find(part, curr_idx)
        if idx == -1:
            return False
        curr_idx = idx + len(part)
        
    return True


ALLOWED_CATEGORIES = {"who", "what", "when", "where", "why", "extra"}
_TAG_COMPONENT_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")


def validate_tag_path(tag: str) -> None:
    if not isinstance(tag, str):
        raise ValueError("Tag must be a string")

    tag = tag.strip()

    if not tag:
        raise ValueError("Tag cannot be empty")

    if tag.startswith("/") or tag.endswith("/"):
        raise ValueError(f"Tag cannot start or end with '/': {tag}")

    if "//" in tag:
        raise ValueError(f"Tag contains an empty path component: {tag}")

    if tag.startswith("#") or ":" in tag:
        raise ValueError(f"Tag contains a category prefix: {tag}")

    parts = tag.split("/")

    if not 2 <= len(parts) <= 4:
        raise ValueError(f"Tag must have depth 2-4: {tag}")

    if any(not part or not _TAG_COMPONENT_RE.fullmatch(part) for part in parts):
        raise ValueError(f"Invalid tag path syntax: {tag}")


def validate_category_tag(category: str, tag: str) -> None:
    if category == "where" and tag.startswith(
        ("tool/", "object/", "animal/", "role/", "person/", "vehicle/")
    ):
        raise ValueError(f"Invalid where tag: {tag}")

    if category == "who" and tag.startswith(
        (
            "tool/", "object/", "animal/", "item/", "location/",
            "place/", "strategy/", "constraint/", "goal/", "reason/",
            "vehicle/", "food/"
        )
    ):
        raise ValueError(f"Invalid who tag: {tag}")


def validate_concept_response_generator(source_text: str):
    """Salvage policy: downstream validate_concepts() already drops individual
    concepts whose evidence doesn't match verbatim and keeps the rest (only
    fails silently to an empty list if none survive). Rejecting the whole
    response here because ONE of possibly 10-20 concepts has a paraphrased
    (non-verbatim) evidence quote forces a full regeneration of every concept,
    and getting every quote verbatim within max_retries gets exponentially
    less likely as concept count grows — observed exhausting all 10 retries
    and aborting the entire case. Mirror the same fix already applied to
    validate_mapping_response_generator: only retry on structural
    malformation or zero usable concepts, not on a per-concept evidence miss.
    """

    def validator(data: dict) -> None:
        if not isinstance(data, dict):
            raise ValueError("Concept response must be an object")

        concepts = data.get("concepts")
        if not isinstance(concepts, list):
            raise ValueError("Concept response requires a concepts list")

        usable = 0
        for concept in concepts:
            if not isinstance(concept, dict):
                continue
            concept_type = str(concept.get("type", "")).strip()
            content = str(concept.get("content", "")).strip()
            evidence = str(concept.get("evidence", "")).strip()
            if not concept_type or not content or not evidence:
                continue
            if not check_evidence_in_source(evidence, source_text):
                continue
            usable += 1

        if concepts and usable == 0:
            raise ValueError(
                "No usable concepts: every concept was malformed or had "
                "evidence not found in source"
            )

    return validator


def validate_mapping_response_generator(candidates: list):
    """Salvage policy: downstream already filters unknown ids, empty fields,
    malformed tags (ingest loop + validate_extraction + Pass 4 pruning), and an
    omitted candidate just yields no tag proposal. Rejecting a whole response
    because one of many candidates is missing or malformed forces expensive
    full retries (observed: 10/10 coverage failures aborting a case), so only
    a response with zero usable mappings is worth retrying."""
    known_ids = {c["id"] for c in candidates}

    def validator(data: dict) -> None:
        if not isinstance(data, dict):
            raise ValueError("Mapping response must be an object")

        mappings = data.get("mappings")
        if not isinstance(mappings, list):
            raise ValueError("Mapping response requires a mappings list")

        usable = 0
        for mapping in mappings:
            if not isinstance(mapping, dict):
                continue
            candidate_id = str(mapping.get("candidate_id", "")).strip()
            category = str(mapping.get("category", "")).strip().lower()
            if candidate_id not in known_ids or category not in ALLOWED_CATEGORIES:
                continue
            try:
                tag = mapping.get("tag")
                validate_tag_path(tag)
                validate_category_tag(category, tag)
            except ValueError:
                continue
            usable += 1

        if candidates and usable == 0:
            raise ValueError("Mapping response contains no usable mappings")

        missing = len(known_ids) - len({
            str(m.get("candidate_id", "")).strip()
            for m in mappings if isinstance(m, dict)
        } & known_ids)
        if missing:
            print(f"  [MAPPING PARTIAL] {missing}/{len(known_ids)} candidates unmapped (accepted; unmapped concepts yield no tags)", flush=True)

    return validator


def validate_pruning_response_generator(proposed_mappings: list):
    """Salvage policy, matching validate_mapping_response_generator.

    Raising on the first syntactically odd tag throws away a whole pruning
    response over one entry, and _TAG_COMPONENT_RE is strict enough that this
    fires constantly: it rejects camelCase (action/buyAlbum), dots
    (organization/350.org), and any non-ASCII letter (activity/sauteing with
    an accent). Those are ordinary model output, not malformation, and a
    retry re-rolls every tag rather than just the offending one, so the
    retries exhaust and the whole case aborts. Observed as the dominant
    failure in the 2026-07-20 runs: 248/277 lane failures and 34 of gemma's
    were "Invalid tag path syntax".

    validate_extraction() below drops these tags individually, so accepting
    the response here loses only the bad tag, not the turn.
    """

    def validator(data: dict) -> None:
        if not isinstance(data, dict):
            raise ValueError("Pruning response must be an object")

        categories = ("who", "what", "when", "where", "why", "extra")

        retained = 0
        for category in categories:
            values = data.get(category)
            if not isinstance(values, list):
                raise ValueError(
                    f"Pruning response requires list: {category}"
                )

            for tag in values:
                try:
                    validate_tag_path(tag)
                    validate_category_tag(category, tag)
                except ValueError:
                    continue
                retained += 1

        if proposed_mappings and retained == 0:
            raise ValueError(
                "Pruning removed every proposed memory concept"
            )

    return validator


# Sampling temperature for all four passes, set by --temperature. gpt-oss's
# recommended sampling is temperature=1.0; greedy (0.0) sends gpt-oss-20b into
# degenerate reasoning loops (measured: same prompt, medium effort — temp 1.0
# finishes in 3.9k tokens, temp 0.0 burns 16k+ without ever emitting content).
# 120b on NRP tolerates 0.0, so that lane keeps the old default.
EXTRACTION_TEMP = 0.0


def generate_with_retry_and_cache(
    llm,
    prompt: str,
    cache_path: Path,
    no_cache: bool,
    provider_errors: list,
    max_retries: int = 10,
    initial_temp: float = None,
    max_tokens: int = 4096,
    validator: Callable[[dict], None] = None
) -> Tuple[str, bool]:
    """Execute LLM generation, returning output text and a cache-hit indicator boolean.
    
    If validator is provided, it must successfully validate the parsed JSON dict
    otherwise the response is considered failed and is retried (avoiding caching malformed responses).
    """
    if not no_cache and cache_path.exists():
        try:
            cached_data = json.loads(cache_path.read_text(encoding="utf-8"))
            parsed = extract_json(cached_data["text"])
            if validator:
                validator(parsed)
            return cached_data["text"], True
        except Exception:
            cache_path.unlink(missing_ok=True)

    temp = EXTRACTION_TEMP if initial_temp is None else initial_temp
    gen_max_tokens = max_tokens
    retry_prompt = prompt
    for attempt in range(max_retries):
        try:
            response = llm.generate(retry_prompt, temperature=temp, max_tokens=gen_max_tokens)
            parsed = extract_json(response.text)
            if validator:
                validator(parsed)
            
            if not no_cache:
                with open(cache_path, "w", encoding="utf-8") as f:
                    json.dump({
                        "text": response.text,
                        "date": response.date,
                        "prompt_tokens": response.prompt_tokens,
                        "completion_tokens": response.completion_tokens
                    }, f, indent=2)
            return response.text, False
        except Exception as e:
            print(f"  [LLM ATTEMPT FAILED] Attempt {attempt+1}/{max_retries} failed: {e}", flush=True)
            err_str = f"{e} {type(e).__name__}".lower()
            is_json_err = isinstance(e, (json.JSONDecodeError, ValueError, TypeError))
            is_transient = any(msg in err_str for msg in provider_errors) or is_json_err
            
            if is_json_err:
                # Keep the run temperature on retry. Forcing 0.0 here (the old
                # behavior) re-triggered the greedy reasoning loop on 20b, so
                # every retry reproduced the same empty response.
                # Escalate on EVERY pass, not just pass 3/4: gpt-oss burns its
                # whole budget in the reasoning channel on some turns (observed
                # finish=length, content='' at 4096 even without json mode), so
                # a same-size retry reproduces the empty response forever.
                gen_max_tokens = min(gen_max_tokens * 2, 32768)
                # Feed the validation error back so the model can self-correct.
                # A blind identical retry at temperature 0 mostly reproduces the
                # same failure (verbatim-evidence misquotes, mapping omissions).
                retry_prompt = (
                    f"{prompt}\n\n### Previous Attempt Rejected\n"
                    f"Your previous response was rejected by a validator: {e}\n"
                    "Fix exactly this problem and return the full corrected JSON. "
                    "Evidence strings must be copied verbatim, character for "
                    "character, from the source text."
                )
                    
            if is_transient and attempt < max_retries - 1:
                wait_time = min(30, 2 ** (attempt + 1))
                time.sleep(wait_time)
            else:
                raise e


def add_candidate_ids(concepts: list[dict], prefix: str) -> list[dict]:
    """Assign unique sequential alphanumeric IDs (e.g. u1, u2) programmatically."""
    return [
        {
            "id": f"{prefix}{index}",
            **concept,
        }
        for index, concept in enumerate(concepts, start=1)
    ]


def validate_concepts(concepts: list[dict], source_text: str) -> list[dict]:
    """Validate that the evidence string of each extracted concept is a literal substring of the source turn."""
    source_norm = normalize_for_matching(source_text)
    valid = []
    
    total_generated = len(concepts)
    rejected_evidence = 0

    for concept in concepts:
        if not isinstance(concept, dict):
            continue
        content = str(concept.get("content", "")).strip()
        evidence = str(concept.get("evidence", "")).strip()
        concept_type = str(concept.get("type", "")).strip()

        if not content or not evidence or not concept_type:
            continue

        if not check_evidence_in_source(evidence, source_text):
            rejected_evidence += 1
            print(f"  [EVIDENCE REJECTED] Content: '{content}' | Evidence: '{evidence}' not found in source.")
            continue

        valid.append({
            "type": concept_type,
            "content": content,
            "evidence": evidence,
        })

    accepted = len(valid)
    if rejected_evidence > 0 or (total_generated > 0 and accepted == 0):
        print(f"  [CONCEPTS STATS] Generated: {total_generated} | Accepted: {accepted} | Rejected (Evidence Mismatch): {rejected_evidence}")

    return valid


def extract_user_concepts(
    llm, user_text: str, history_context: str, case_dir: Path, no_cache: bool, provider_errors: list
) -> Tuple[list, bool]:
    """Pass 1: Extract, validate, and ID user concepts."""
    prompt = format_user_concept_prompt(user_text, history_context)
    cache_p = get_cache_path(prompt, case_dir)
    res_text, cached = generate_with_retry_and_cache(
        llm, prompt, cache_p, no_cache, provider_errors, max_tokens=4096,
        validator=validate_concept_response_generator(user_text)
    )
    
    data = extract_json(res_text)
    concepts = data.get("concepts", []) if isinstance(data, dict) else []
    validated = validate_concepts(concepts, user_text)
    return add_candidate_ids(validated, "u"), cached


def extract_assistant_concepts(
    llm, user_text: str, assistant_text: str, case_dir: Path, no_cache: bool, provider_errors: list
) -> Tuple[list, bool]:
    """Pass 2: Extract, validate, and ID assistant concepts."""
    if not assistant_text:
        return [], True
        
    prompt = format_assistant_concept_prompt(user_text, assistant_text)
    cache_p = get_cache_path(prompt, case_dir)
    res_text, cached = generate_with_retry_and_cache(
        llm, prompt, cache_p, no_cache, provider_errors, max_tokens=4096,
        validator=validate_concept_response_generator(assistant_text)
    )
    
    data = extract_json(res_text)
    concepts = data.get("concepts", []) if isinstance(data, dict) else []
    validated = validate_concepts(concepts, assistant_text)
    return add_candidate_ids(validated, "a"), cached


def map_concepts_to_proposed_tags(
    llm, candidates: list, current_tags: list, user_text: str, assistant_text: str,
    case_dir: Path, no_cache: bool, provider_errors: list
) -> Tuple[list, bool]:
    """Pass 3: Map candidate concepts to categories and tags with keep/drop actions."""
    prompt = format_concept_mapping_prompt(candidates, current_tags, user_text, assistant_text)
    cache_p = get_cache_path(prompt, case_dir)
    res_text, cached = generate_with_retry_and_cache(
        llm, prompt, cache_p, no_cache, provider_errors, max_tokens=8192,
        validator=validate_mapping_response_generator(candidates)
    )
    
    data = extract_json(res_text)
    mappings = data.get("mappings", []) if isinstance(data, dict) else []
    return mappings, cached


def prune_and_canonicalize_tags(
    llm, proposed_mappings: list, current_tags: list,
    case_dir: Path, no_cache: bool, provider_errors: list
) -> Tuple[dict, bool]:
    """Pass 4: Canonicalize proposed mappings and prune redundancies against current ontology."""
    prompt = format_pruning_prompt(proposed_mappings, current_tags)
    cache_p = get_cache_path(prompt, case_dir)
    res_text, cached = generate_with_retry_and_cache(
        llm, prompt, cache_p, no_cache, provider_errors, max_tokens=8192,
        validator=validate_pruning_response_generator(proposed_mappings)
    )
    
    data = extract_json(res_text)
    for cat in ["who", "what", "when", "where", "why", "extra"]:
        if cat not in data or not isinstance(data[cat], list):
            data[cat] = []
    return data, cached


FORBIDDEN_EMPTY_TAGS = {"n/a", "none", "unknown", ""}

def validate_extraction(result: dict) -> dict:
    """Deterministic programmatic validation over pruned tag lists."""
    categories = ("who", "what", "when", "where", "why", "extra")

    for category in categories:
        cleaned = []
        seen = set()

        for item in result.get(category, []):
            if not isinstance(item, str):
                continue
            tag = item.strip().lower()

            if tag in FORBIDDEN_EMPTY_TAGS:
                continue

            if tag in seen:
                continue

            # The pruning validator now accepts a response that carries a few
            # syntactically odd tags rather than rejecting the whole thing, so
            # this is where they get dropped. Lowercasing above already
            # rescues camelCase; what remains are dots, accents, and other
            # characters _TAG_COMPONENT_RE excludes, which would otherwise
            # enter the ontology as junk nodes.
            try:
                validate_tag_path(tag)
            except ValueError:
                continue

            # Category-specific type-check constraints
            if category == "where" and tag.startswith(
                ("tool/", "object/", "animal/", "role/", "person/")
            ):
                continue

            if category == "who" and tag.startswith(
                ("tool/", "object/", "animal/", "item/", "location/", "place/", "strategy/", "constraint/", "goal/", "reason/")
            ):
                continue

            cleaned.append(tag)
            seen.add(tag)

        result[category] = cleaned

    return result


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

    print(f"[{case.question_id}] Starting...", flush=True)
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

    # Retain the single previous interaction of history context across the complete case (crossing session boundaries)
    previous_user_text = ""
    previous_assistant_text = ""

    # Ingestion diagnostics tracking will be calculated from the final ontology and disk files.

    for s_idx, session in enumerate(sorted_sessions):
        log(f"  [{s_idx + 1}/{len(sorted_sessions)}] Session {session.session_id}")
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
            user_text = user_turn.content.strip()
            assistant_text = assistant_turn.content.strip() if assistant_turn else ""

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

            if previous_user_text or previous_assistant_text:
                history_context = f"User: {previous_user_text}\nAssistant: {previous_assistant_text}"
            else:
                history_context = "None"

            # Run 4-pass concept-based extraction and canonicalization
            user_concepts, p1_cached = extract_user_concepts(
                llm, user_text, history_context, case_dir, no_cache, provider_errors
            )
            assistant_concepts, p2_cached = extract_assistant_concepts(
                llm, user_text, assistant_text, case_dir, no_cache, provider_errors
            )
            
            # Combine all candidate concepts
            candidates = user_concepts + assistant_concepts
            
            p3_cached, p4_cached = True, True
            if not candidates:
                # No concepts extracted, skip Passes 3 and 4 entirely
                pruned_tags = {"who": [], "what": [], "when": [], "where": [], "why": [], "extra": []}
                p3_status = "skip"
                p4_status = "skip"
            else:
                current_tags = tg.engine.ontology.get_all_tags()
                mapping_result, p3_cached = map_concepts_to_proposed_tags(
                    llm, candidates, current_tags, user_text, assistant_text, case_dir, no_cache, provider_errors
                )
                
                # Format mapping records to pass to Pass 4
                proposed_mappings = []
                candidate_by_id = {c["id"]: c for c in candidates}
                for m in mapping_result:
                    if not isinstance(m, dict):
                        continue
                    candidate_id = str(m.get("candidate_id", "")).strip()
                    category = str(m.get("category", "")).strip().lower()
                    tag = str(m.get("tag", "")).strip()
                    if candidate_id in candidate_by_id and category and tag:
                        cand = candidate_by_id[candidate_id]
                        proposed_mappings.append({
                            "candidate_id": candidate_id,
                            "candidate_content": cand.get("content", ""),
                            "candidate_type": cand.get("type", ""),
                            "category": category,
                            "tag": tag
                        })
                        
                # Run canonicalization & pruning against the ontology
                pruned_tags, p4_cached = prune_and_canonicalize_tags(
                    llm, proposed_mappings, current_tags, case_dir, no_cache, provider_errors
                )
                p3_status = "cache" if p3_cached else "LIVE"
                p4_status = "cache" if p4_cached else "LIVE"
            
            # Deterministic post-validation on the tag lists directly
            validated_mapping = validate_extraction(pruned_tags)
            
            # downstream format: list of tag strings per category + summary (which is empty string)
            flat_tags = {
                category: validated_mapping.get(category, [])
                for category in ("who", "what", "when", "where", "why", "extra")
            }
            flat_tags["summary"] = ""
            
            # Only add failure marker when all categories are empty
            has_any_tag = any(
                flat_tags.get(category)
                for category in ("who", "what", "when", "where", "why", "extra")
            )
            if not has_any_tag:
                print(f"  [WARNING] Case {case.question_id} Session {session.session_id} Turn {turn_num} produced no tags. Falling back to 'system/extraction_failed'.", flush=True)
                flat_tags["extra"] = ["system/extraction_failed"]

            # graph.py's remember() treats 'what' as mandatory and raises if it's
            # empty even when other categories have tags — that raise propagates
            # all the way up and aborts the whole case (turns already saved for
            # this case are kept, but the run never reaches the remaining
            # sessions). Give 'what' the same synthetic fallback as the
            # no-tags-at-all case above instead of letting one turn's missing
            # 'what' sink every later turn in the case.
            if not flat_tags.get("what"):
                print(f"  [WARNING] Case {case.question_id} Session {session.session_id} Turn {turn_num} missing 'what' tag. Falling back to 'system/extraction_failed'.", flush=True)
                flat_tags["what"] = ["system/extraction_failed"]



            merged_json_str = json.dumps(flat_tags, indent=2)

            # Consolidate cache status for logging
            p1_status = "cache" if p1_cached else "LIVE"
            p2_status = "skip" if not assistant_text else ("cache" if p2_cached else "LIVE")
            
            # Print turn progress atomically (always on, showing real-time progress across all threads)
            print(f"[{case.question_id}] S{s_idx + 1}/{len(sorted_sessions)} T{turn_num}: "
                  f"User={p1_status} Assist={p2_status} Map={p3_status} Prune={p4_status}", flush=True)

            class MergedLLMResponse:
                def __init__(self, text):
                    self.text = text
            response = MergedLLMResponse(merged_json_str)

            conversation_text = f"### User\n{user_text}"
            if assistant_text:
                conversation_text += f"\n\n---\n\n### Assistant\n{assistant_text}"

            tg.remember({
                "prompt": conversation_text,
                "response": response.text,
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
    
    # Matches tags like "#what:internet/speed"
    NOTE_TAG_RE = re.compile(
        r"#(who|what|when|where|why|extra):([a-zA-Z0-9_-]+(?:/[a-zA-Z0-9_-]+){1,3})"
    )
    
    for note_path in case_dir.glob("*.md"):
        if note_path.name == "ontology.md":
            continue
        try:
            content = note_path.read_text(encoding="utf-8")
            if "system/extraction_failed" in content:
                extraction_failures_count += 1
                
            for category, tag in NOTE_TAG_RE.findall(content):
                if tag != "n/a" and tag.lower() != "me" and tag != "system/extraction_failed":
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

    print(f"[{case.question_id}] [DIAGNOSTICS] Case {case.question_id}: Pct Depth>=2: {pct_depth_ge_2:.1f}% | Avg Depth: {avg_depth:.2f} | Top-level Parents: {num_top_level_parents} | Flat Tags: {flat_tags_count} | Extraction Failures: {extraction_failures_count}", flush=True)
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
    parser.add_argument("--offset", type=int, default=0,
                        help="Skip the first N cases (dataset order) before applying "
                             "--limit. Lets multiple backends/endpoints each take a "
                             "disjoint case range against the same output dir.")
    parser.add_argument("--no-cache", action="store_true", help="Disable prompt caching")
    parser.add_argument("--no-json-mode", action="store_true", help="Disable strict JSON mode")
    parser.add_argument("--extraction-version", default="four_pass_hierarchical_v1",
                        help="Version of the extraction method/prompts to isolate outputs")
    parser.add_argument("--workers", type=int, default=1,
                        help="Number of cases to ingest in parallel (case-level concurrency). "
                             "Capped at 16 (NRP per-user limit). Turns within a case stay sequential.")
    parser.add_argument("--reasoning-effort", default=None, choices=["low", "medium", "high"],
                        help="gpt-oss reasoning budget. NRP default acts like high "
                             "(~88s/call); low measured ~22s/call. Recorded nowhere in "
                             "output paths — bump --extraction-version if this matters.")
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="Sampling temperature for all passes. Use 1.0 for "
                             "gpt-oss-20b on vLLM: greedy decoding loops in the "
                             "reasoning channel and returns empty content.")
    parser.add_argument("--question-types", default=None,
                        help="Comma-separated question_type filter applied "
                             "before --offset/--limit (e.g. "
                             "'single-session-assistant,knowledge-update'). "
                             "Cases keep their dataset order after filtering, so "
                             "offset/limit still split the filtered subset.")

    args = parser.parse_args()

    global EXTRACTION_TEMP
    EXTRACTION_TEMP = args.temperature

    dataset_path = Path(args.dataset)
    dataset_name = dataset_path.stem
    model_name = args.model.replace("/", "_").replace(":", "_")
    base_out_dir = Path(f"data/longmemeval/{dataset_name}/tag_graph/{args.provider}/{model_name}/{args.extraction_version}")

    if not dataset_path.exists():
        print(f"Dataset not found at {dataset_path}")
        return

    print(f"Loading dataset: {dataset_path}")
    cases = load_dataset(str(dataset_path))

    if args.question_types:
        wanted = {t.strip() for t in args.question_types.split(",") if t.strip()}
        before = len(cases)
        cases = [c for c in cases if c.question_type in wanted]
        print(f"Filtered by question_types {sorted(wanted)}: "
              f"{len(cases)}/{before} cases")

    # Auth — one client is shared across worker threads (the OpenAI SDK client
    # is thread-safe; only the per-case TagGraph holds mutable state).
    llm = get_llm(args.provider, args.model, api_key=args.api_key, base_url=args.url,
                  json_mode=not args.no_json_mode, reasoning_effort=args.reasoning_effort)
    print(f"Using {args.provider} client ({args.model}) | JSON Mode: {not args.no_json_mode}")

    cases_to_run = cases[args.offset:args.offset + args.limit]
    # The 16-worker cap is NRP's per-user concurrency limit — it only applies
    # to the hosted API. Self-hosted vLLM/LM Studio endpoints batch far more
    # in-flight requests, so let them take whatever --workers asks for.
    worker_cap = 16 if args.provider == "openai" else 64
    workers = max(1, min(args.workers, worker_cap, len(cases_to_run)))
    if args.workers > worker_cap:
        print(f"Note: capping --workers at {worker_cap} for provider {args.provider}.")
    print(f"Processing {len(cases_to_run)} cases with {workers} worker(s)...")

    if workers == 1:
        # Sequential path keeps the detailed inline progress output.
        for case in cases_to_run:
            try:
                process_one_case(case, base_out_dir, llm, args.provider,
                                 no_cache=args.no_cache, verbose=True)
            except Exception as e:
                import traceback
                print("\n[CASE FAILED] Traceback:")
                traceback.print_exc()
                print(f"[CASE FAILED] {case.question_id}: {e}")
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
                          f"({r['turns']} turns, {r['ontology']} tags)", flush=True)
                except Exception as e:
                    # One bad case must not sink the batch.
                    print(f"[{done}/{total}] FAILED {case.question_id}: {e}", flush=True)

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
