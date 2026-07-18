import sys
import unicodedata
import os
import re
import json
import hashlib
import argparse
import time
import subprocess
import threading
import queue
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

from src.evaluations.longmemeval_loader import load_dataset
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


def normalize_match_segment(text: str) -> str:
    """Normalize formatting while preserving token order."""
    text = unicodedata.normalize("NFKC", text).casefold()

    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = text.replace("\u2018", "'").replace("\u2019", "'")
    text = text.replace("\u2013", "-").replace("\u2014", "-")
    text = text.replace("\u00d7", "*")

    # Preserve visible text from Markdown links.
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)

    # Remove common Markdown formatting markers.
    text = re.sub(r"[`*_~]", "", text)

    # Match words rather than punctuation and formatting.
    text = re.sub(r"[^\w]+", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip()


def check_evidence_in_source(evidence: str, source_text: str) -> bool:
    """Check contiguous or explicitly ellipsized evidence in source order."""
    source_norm = normalize_match_segment(source_text)

    raw_evidence = evidence.replace("\u2026", "...")
    raw_parts = re.split(r"\.{2,}", raw_evidence)

    parts = [
        normalize_match_segment(part)
        for part in raw_parts
        if normalize_match_segment(part)
    ]

    if not parts:
        return False

    current_position = 0
    for part in parts:
        index = source_norm.find(part, current_position)
        if index == -1:
            return False
        current_position = index + len(part)

    return True


ALLOWED_CATEGORIES = {"who", "what", "when", "where", "why", "extra"}

def normalize_category_name(cat: str) -> str:
    if not isinstance(cat, str):
        return "extra"
    cat_clean = cat.strip().lower()
    if cat_clean not in ALLOWED_CATEGORIES:
        return "extra"
    return cat_clean

def normalize_pruned_response_dict(data: dict) -> None:
    """Normalize top-level keys in Pass 4 JSON response in-place."""
    if not isinstance(data, dict):
        return
    keys = list(data.keys())
    for key in keys:
        norm_key = normalize_category_name(key)
        if norm_key != key:
            value = data.pop(key)
            if isinstance(value, list):
                if norm_key in data and isinstance(data[norm_key], list):
                    data[norm_key].extend(value)
                else:
                    data[norm_key] = value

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


def validate_mapping_coverage(mappings: list[dict], candidates: list[dict]) -> bool:
    """Verify that mapping returned exactly one entry per candidate_id with no duplicates or omissions."""
    expected = {c["id"] for c in candidates}
    returned = [
        str(m.get("candidate_id", "")).strip()
        for m in mappings
        if isinstance(m, dict)
    ]
    return set(returned) == expected and len(returned) == len(expected)


def validate_concept_response_generator(source_text: str, history_context: str, context_log: str = "", log_fn: Callable[[str], None] = print):
    def validator(data: dict, soft: bool = False) -> None:
        if not isinstance(data, dict):
            raise ValueError("Concept response must be an object")

        concepts = data.get("concepts")
        if not isinstance(concepts, list):
            raise ValueError("Concept response requires a concepts list")

        valid_concepts = []
        malformed_concepts = 0
        prefix = f"[{context_log}] " if context_log else ""

        for concept in concepts:
            if not isinstance(concept, dict):
                malformed_concepts += 1
                continue

            concept_type = str(concept.get("type", "")).strip()
            content = str(concept.get("content", "")).strip()
            evidence = str(concept.get("evidence", "")).strip()

            if not concept_type or not content or not evidence:
                malformed_concepts += 1
                continue

            # 1. Check if evidence is in the current turn
            if check_evidence_in_source(evidence, source_text):
                valid_concepts.append(concept)
            # 2. Else check if it leaked from the history context
            elif check_evidence_in_source(evidence, history_context):
                # Safe to silently strip history leaks immediately (doesn't trigger retry)
                log_fn(f"  {prefix}[STRIPPED] Discarded history leak: {evidence!r}")
                continue
            # 3. Else it is a completely invalid/hallucinated concept
            else:
                if soft:
                    # Final attempt fallback: discard so the case doesn't abort
                    log_fn(f"  {prefix}[SOFT DISCARD] Discarded invalid concept: {evidence!r}")
                    continue
                else:
                    # Triggers a retry with increased temperature
                    raise ValueError(
                        f"Concept evidence is not in source: {evidence!r}"
                    )

        if malformed_concepts and not soft:
            raise ValueError(
                f"{malformed_concepts} concept(s) have empty or invalid fields"
            )

        data["concepts"] = valid_concepts

    return validator


def transliterate_tag(tag: str) -> str:
    if not isinstance(tag, str):
        return tag
    # Decompose unicode characters (e.g. é -> e + accent mark)
    nfkd_form = unicodedata.normalize('NFKD', tag)
    # Encode as ASCII, ignoring non-ASCII characters, then decode back to string
    return nfkd_form.encode('ASCII', 'ignore').decode('ASCII')


def validate_mapping_response_generator(candidates: list):
    def validator(data: dict, soft: bool = False) -> None:
        if not isinstance(data, dict):
            raise ValueError("Mapping response must be an object")

        mappings = data.get("mappings")
        if not isinstance(mappings, list):
            raise ValueError("Mapping response requires a mappings list")

        # Normalize category names and transliterate tags in-place
        for mapping in mappings:
            if isinstance(mapping, dict):
                if "category" in mapping:
                    mapping["category"] = normalize_category_name(mapping["category"])
                if "tag" in mapping and isinstance(mapping["tag"], str):
                    mapping["tag"] = transliterate_tag(mapping["tag"])

        if not validate_mapping_coverage(mappings, candidates):
            raise ValueError(
                "Mapping response does not cover all candidates exactly once"
            )

        for mapping in mappings:
            category = mapping.get("category")
            if category not in ALLOWED_CATEGORIES:
                raise ValueError(f"Invalid mapping category: {category!r}")

            tag = mapping.get("tag")
            validate_tag_path(tag)
            validate_category_tag(category, tag)

    return validator


def validate_pruning_response_generator(proposed_mappings: list):
    def validator(data: dict, soft: bool = False) -> None:
        if not isinstance(data, dict):
            raise ValueError("Pruning response must be an object")

        # Normalize pruning response keys in-place (moving non-standard keys to extra)
        normalize_pruned_response_dict(data)

        categories = ("who", "what", "when", "where", "why", "extra")

        for category in categories:
            if category not in data:
                data[category] = []
            elif not isinstance(data[category], list):
                raise ValueError(
                    f"Pruning response requires list: {category}"
                )

            # Transliterate tags in-place
            cleaned_list = []
            for tag in data[category]:
                if isinstance(tag, str):
                    tag = transliterate_tag(tag)
                cleaned_list.append(tag)
            data[category] = cleaned_list

            for tag in data[category]:
                validate_tag_path(tag)
                validate_category_tag(category, tag)

        retained = sum(len(data.get(category, [])) for category in categories)

        if proposed_mappings and retained == 0:
            raise ValueError(
                "Pruning removed every proposed memory concept"
            )

    return validator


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
    log_fn: Callable[[str], None] = print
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
                # Soft validation is always safe for reading already written cache
                validator(parsed, soft=True)
            cleaned_text = json.dumps(parsed, ensure_ascii=False)
            if cleaned_text != cached_data["text"]:
                cached_data["text"] = cleaned_text
                cache_path.write_text(json.dumps(cached_data, indent=2), encoding="utf-8")
            return cleaned_text, True
        except Exception:
            cache_path.unlink(missing_ok=True)
    temp = initial_temp
    gen_max_tokens = max_tokens
    validation_failures = 0
    max_validation_retries = 3
    network_failures = 0

    while True:
        try:
            response = llm.generate(prompt, temperature=temp, max_tokens=gen_max_tokens)
            parsed = extract_json(response.text)
            
            is_final_validation = (validation_failures >= max_validation_retries - 1)
            if validator:
                validator(parsed, soft=is_final_validation)
            
            cleaned_text = json.dumps(parsed, ensure_ascii=False)
            if not no_cache:
                with open(cache_path, "w", encoding="utf-8") as f:
                    json.dump({
                        "text": cleaned_text,
                        "date": response.date,
                        "prompt_tokens": response.prompt_tokens,
                        "completion_tokens": response.completion_tokens
                    }, f, indent=2)
            return cleaned_text, False
        except Exception as e:
            prefix = f"[{context_log}] " if context_log else ""
            err_str = f"{e} {type(e).__name__}".lower()
            
            # Detect terminal auth/quota errors and fail immediately
            if "unauthorized" in err_str or "401" in err_str or "unauthenticated" in err_str:
                log_fn(f"  {prefix}[CRITICAL AUTH ERROR] Received 401/Unauthorized. Aborting run.")
                raise e
                
            is_json_err = isinstance(e, (json.JSONDecodeError, ValueError, TypeError))
            
            if is_json_err:
                validation_failures += 1
                log_fn(f"  {prefix}[VALIDATION ATTEMPT FAILED] Attempt {validation_failures}/{max_validation_retries} failed: {e}")
                if validation_failures >= max_validation_retries:
                    raise e
                # Dynamically increase temperature to encourage valid formatting
                temp = min(1.0, initial_temp + 0.3 * validation_failures)
                if max_tokens >= 8192:
                    gen_max_tokens = min(gen_max_tokens * 2, 32768)
            else:
                network_failures += 1
                log_fn(f"  {prefix}[LLM ATTEMPT FAILED] Attempt {network_failures}/{max_retries} failed: {e}")
                if network_failures >= max_retries:
                    raise e
                    
            is_transient = is_json_err or is_transient_error_text(err_str)
            
            if is_transient:
                import random
                # Cap retry sleep at 60 seconds and add random jitter (0 to 10 seconds)
                wait_time = min(60, 2 ** (network_failures + validation_failures)) + random.uniform(0, 10)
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


def validate_concepts(concepts: list[dict], source_text: str, context_log: str = "", log_fn: Callable[[str], None] = print) -> list[dict]:
    valid = []
    
    total_generated = len(concepts)
    rejected_evidence = 0
    prefix = f"[{context_log}] " if context_log else ""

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
            log_fn(f"  {prefix}[EVIDENCE REJECTED] Content: {content!r} | Evidence: {evidence!r}")
            continue

        valid.append({
            "type": concept_type,
            "content": content,
            "evidence": evidence,
        })

    accepted = len(valid)
    if rejected_evidence > 0 or (total_generated > 0 and accepted == 0):
        log_fn(f"  {prefix}[CONCEPTS STATS] Generated: {total_generated} | Accepted: {accepted} | Rejected (Evidence Mismatch): {rejected_evidence}")

    return valid


def extract_user_concepts(
    llm, user_text: str, history_context: str, case_dir: Path, no_cache: bool, provider_errors: list,
    context_log: str = "", log_fn: Callable[[str], None] = print
) -> Tuple[list, bool]:
    """Pass 1: Extract, validate, and ID user concepts."""
    prompt = format_user_concept_prompt(user_text, history_context)
    cache_p = get_cache_path(prompt, case_dir)
    res_text, cached = generate_with_retry_and_cache(
        llm, prompt, cache_p, no_cache, provider_errors, max_tokens=4096,
        validator=validate_concept_response_generator(user_text, history_context, context_log, log_fn),
        context_log=context_log,
        log_fn=log_fn
    )
    
    data = extract_json(res_text)
    concepts = data.get("concepts", []) if isinstance(data, dict) else []
    validated = validate_concepts(concepts, user_text, context_log, log_fn)
    return add_candidate_ids(validated, "u"), cached


def extract_assistant_concepts(
    llm, user_text: str, assistant_text: str, case_dir: Path, no_cache: bool, provider_errors: list,
    context_log: str = "", log_fn: Callable[[str], None] = print
) -> Tuple[list, bool]:
    """Pass 2: Extract, validate, and ID assistant concepts."""
    if not assistant_text:
        return [], True
        
    prompt = format_assistant_concept_prompt(user_text, assistant_text)
    cache_p = get_cache_path(prompt, case_dir)
    res_text, cached = generate_with_retry_and_cache(
        llm, prompt, cache_p, no_cache, provider_errors, max_tokens=4096,
        validator=validate_concept_response_generator(assistant_text, user_text, context_log, log_fn),
        context_log=context_log,
        log_fn=log_fn
    )
    
    data = extract_json(res_text)
    concepts = data.get("concepts", []) if isinstance(data, dict) else []
    validated = validate_concepts(concepts, assistant_text, context_log, log_fn)
    return add_candidate_ids(validated, "a"), cached


def map_concepts_to_proposed_tags(
    llm, candidates: list, current_tags: list, user_text: str, assistant_text: str,
    case_dir: Path, no_cache: bool, provider_errors: list,
    context_log: str = "", log_fn: Callable[[str], None] = print
) -> Tuple[list, bool]:
    """Pass 3: Map candidate concepts to categories and tags with keep/drop actions."""
    prompt = format_concept_mapping_prompt(candidates, current_tags, user_text, assistant_text)
    cache_p = get_cache_path(prompt, case_dir)
    res_text, cached = generate_with_retry_and_cache(
        llm, prompt, cache_p, no_cache, provider_errors, max_tokens=8192,
        validator=validate_mapping_response_generator(candidates),
        context_log=context_log,
        log_fn=log_fn
    )
    
    data = extract_json(res_text)
    mappings = data.get("mappings", []) if isinstance(data, dict) else []
    for mapping in mappings:
        if isinstance(mapping, dict) and "category" in mapping:
            mapping["category"] = normalize_category_name(mapping["category"])
    return mappings, cached


def prune_and_canonicalize_tags(
    llm, proposed_mappings: list, current_tags: list,
    case_dir: Path, no_cache: bool, provider_errors: list,
    context_log: str = "", log_fn: Callable[[str], None] = print
) -> Tuple[dict, bool]:
    """Pass 4: Canonicalize proposed mappings and prune redundancies against current ontology."""
    prompt = format_pruning_prompt(proposed_mappings, current_tags)
    cache_p = get_cache_path(prompt, case_dir)
    res_text, cached = generate_with_retry_and_cache(
        llm, prompt, cache_p, no_cache, provider_errors, max_tokens=8192,
        validator=validate_pruning_response_generator(proposed_mappings),
        context_log=context_log,
        log_fn=log_fn
    )
    
    data = extract_json(res_text)
    normalize_pruned_response_dict(data)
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


def process_one_case_with_retries(case, base_out_dir: Path, llm, provider: str,
                                  no_cache: bool = False, verbose: bool = True,
                                  case_idx: int = None, total_cases: int = None,
                                  worker_id: int = None) -> dict:
    for case_attempt in range(1, 4):
        try:
            return process_one_case(case, base_out_dir, llm, provider,
                                    no_cache, verbose, case_idx, total_cases, worker_id)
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
                print(f"[{case_idx}/{total_cases}] {case.question_id} - provider failure; case retry {case_attempt + 1}/3. Waiting...", flush=True)

            import random
            time.sleep(60 * case_attempt + random.uniform(0, 15))


# Thread-safe global progress state for the dashboard
dashboard_lock = threading.RLock()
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
        lines.append(f"Progress: {total_completed + total_failed}/{total_cases_count} cases | Success: {total_completed} | Failed: {total_failed}")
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
                     no_cache: bool = False, verbose: bool = True,
                     case_idx: int = None, total_cases: int = None,
                     worker_id: int = None) -> dict:
    case_dir = base_out_dir / case.question_id
    case_dir.mkdir(parents=True, exist_ok=True)
    log_file_path = case_dir / "ingestion.log"
    log_file = open(log_file_path, "a", encoding="utf-8")
    try:
        return _process_one_case_impl(case, base_out_dir, llm, provider, no_cache, verbose, case_idx, total_cases, worker_id, log_file)
    finally:
        log_file.close()
        if worker_id is not None:
            with dashboard_lock:
                worker_statuses[worker_id] = "Idle"
                draw_dashboard()


def _process_one_case_impl(case, base_out_dir: Path, llm, provider: str,
                           no_cache: bool, verbose: bool,
                           case_idx: int, total_cases: int,
                           worker_id: int, log_file) -> dict:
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
    start_prefix = f"[{case_idx}/{total_cases}] Starting {case.question_id}..." if (case_idx is not None and total_cases is not None) else f"[{case.question_id}] Starting..."
    log_fn(start_prefix)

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
            context_log = f"{case.question_id} S{s_idx + 1} T{turn_num}"
            
            update_status(f"S{s_idx + 1}/{len(sorted_sessions)} T{turn_num}: User=running Assist=pending Map=pending Prune=pending")
            user_concepts, p1_cached = extract_user_concepts(
                llm, user_text, history_context, case_dir, no_cache, provider_errors,
                context_log=context_log, log_fn=log_fn
            )
            p1_status = "cache" if p1_cached else "LIVE"

            p2_status = "skip" if not assistant_text else "running"
            update_status(f"S{s_idx + 1}/{len(sorted_sessions)} T{turn_num}: User={p1_status} Assist={p2_status} Map=pending Prune=pending")
            if not assistant_text:
                p2_cached = True
                assistant_concepts = []
            else:
                assistant_concepts, p2_cached = extract_assistant_concepts(
                    llm, user_text, assistant_text, case_dir, no_cache, provider_errors,
                    context_log=context_log, log_fn=log_fn
                )
                p2_status = "cache" if p2_cached else "LIVE"
            
            # Combine all candidate concepts
            candidates = user_concepts + assistant_concepts
            
            p3_status = "skip" if not candidates else "running"
            p4_status = "skip" if not candidates else "pending"
            update_status(f"S{s_idx + 1}/{len(sorted_sessions)} T{turn_num}: User={p1_status} Assist={p2_status} Map={p3_status} Prune={p4_status}")

            p3_cached, p4_cached = True, True
            if not candidates:
                # No concepts extracted, skip Passes 3 and 4 entirely
                pruned_tags = {"who": [], "what": [], "when": [], "where": [], "why": [], "extra": []}
                p3_status = "skip"
                p4_status = "skip"
            else:
                current_tags = tg.engine.ontology.get_all_tags()
                mapping_result, p3_cached = map_concepts_to_proposed_tags(
                    llm, candidates, current_tags, user_text, assistant_text, case_dir, no_cache, provider_errors,
                    context_log=context_log, log_fn=log_fn
                )
                p3_status = "cache" if p3_cached else "LIVE"
                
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
                        
                update_status(f"S{s_idx + 1}/{len(sorted_sessions)} T{turn_num}: User={p1_status} Assist={p2_status} Map={p3_status} Prune=running")
                # Run canonicalization & pruning against the ontology
                pruned_tags, p4_cached = prune_and_canonicalize_tags(
                    llm, proposed_mappings, current_tags, case_dir, no_cache, provider_errors,
                    context_log=context_log, log_fn=log_fn
                )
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
                warn_prefix = f"[{case_idx}/{total_cases} {case.question_id}]" if (case_idx is not None and total_cases is not None) else f"[{case.question_id}]"
                log_fn(f"  {warn_prefix} [WARNING] Session {session.session_id} Turn {turn_num} produced no tags. Falling back to 'system/extraction_failed'.")
                flat_tags["extra"] = ["system/extraction_failed"]
                


            merged_json_str = json.dumps(flat_tags, indent=2)

            # Consolidate cache status for logging
            p1_status = "cache" if p1_cached else "LIVE"
            p2_status = "skip" if not assistant_text else ("cache" if p2_cached else "LIVE")
            
            # Print turn progress atomically (always on, showing real-time progress across all threads)
            prefix = f"[{case_idx}/{total_cases} {case.question_id}]" if (case_idx is not None and total_cases is not None) else f"[{case.question_id}]"
            log_fn(f"{prefix} S{s_idx + 1}/{len(sorted_sessions)} T{turn_num}: User={p1_status} Assist={p2_status} Map={p3_status} Prune={p4_status}")
            update_status(f"S{s_idx + 1}/{len(sorted_sessions)} T{turn_num}: User={p1_status} Assist={p2_status} Map={p3_status} Prune={p4_status}")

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

    diag_prefix = f"[{case_idx}/{total_cases} {case.question_id}]" if (case_idx is not None and total_cases is not None) else f"[{case.question_id}]"
    log_fn(f"{diag_prefix} [DIAGNOSTICS] Case {case.question_id}: Pct Depth>=2: {pct_depth_ge_2:.1f}% | Avg Depth: {avg_depth:.2f} | Top-level Parents: {num_top_level_parents} | Flat Tags: {flat_tags_count} | Extraction Failures: {extraction_failures_count}")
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
    parser.add_argument("--extraction-version", default="four_pass_hierarchical_v1",
                        help="Version of the extraction method/prompts to isolate outputs")
    parser.add_argument("--workers", type=int, default=1,
                        help="Number of cases to ingest in parallel (case-level concurrency). "
                             "Capped at 16 (NRP per-user limit). Turns within a case stay sequential.")

    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    dataset_name = dataset_path.stem
    model_name = args.model.replace("/", "_").replace(":", "_")
    base_out_dir = Path(f"data/longmemeval/{dataset_name}/tag_graph/{args.provider}/{model_name}/{args.extraction_version}")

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
                                              no_cache=args.no_cache, verbose=True,
                                              case_idx=idx, total_cases=total_cases_count)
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
                                                     args.no_cache, False, idx, total, w_id)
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
