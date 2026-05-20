import json
import re
from typing import Tuple, List

from .canonical import CATEGORIES

EXTRACTION_PROMPT = """
Extract the 5Ws from the following text:
Return strictly JSON with keys: who, what, when, where, why, summary.
Existing Ontology Tags (Reference):
{tags}

Text: {text}
"""

_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)


def format_extraction_prompt(text: str, tags: list[str]) -> str:
    tags_string = ", ".join(tags) if tags else "n/a"
    return EXTRACTION_PROMPT.format(text=text, tags=tags_string)


def format_response(response: str) -> Tuple[List[Tuple[str, str]], str]:
    """Parses the LLM's JSON response into ([(category, tag), ...], summary).

    Each 5W key may map to a single string or a list of strings; both are
    normalised into one (cat, tag) pair per value. Missing keys are skipped.
    """
    data = _extract_json(response)

    tags: List[Tuple[str, str]] = []
    for cat in CATEGORIES:
        raw = data.get(cat)
        if raw is None:
            continue
        values = raw if isinstance(raw, list) else [raw]
        for v in values:
            if not isinstance(v, str):
                continue
            v = v.strip()
            if v and v.lower() != "n/a":
                tags.append((cat, v))

    summary = data.get("summary", "")
    if not isinstance(summary, str):
        summary = str(summary)

    return tags, summary.strip()


def _extract_json(response: str) -> dict:
    text = response.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    match = _JSON_OBJECT_RE.search(text)
    if not match:
        raise ValueError(f"No JSON object found in response: {response!r}")
    return json.loads(match.group(0))
