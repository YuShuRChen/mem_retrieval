import json
import re
from typing import Dict, List, Tuple

from .canonical import CATEGORIES
from .models import RetrievalHit

EXTRACTION_PROMPT = """
Extract the 5Ws from the following text.
Return strictly JSON with keys: who, what, when, where, why, summary.

Instructions:
1. The 'what' category is the most important. If there is no clear subject, you must synthesize a 1-3 word phrase describing the core action or topic. 
2. Prefer non-empty values for 'who' and 'what' whenever possible.
3. Use the Existing Ontology Tags below as a primary reference.
4. If a term is ambiguous (e.g., 'apple' as a company vs fruit), use the specific hierarchical path from the ontology (e.g., 'company/apple') to ensure precision.
5. If no existing tag matches, create a descriptive new tag. Prefer hierarchical paths (e.g., 'location/city/new_york') if appropriate.
6. For any category that is irrelevant or unknown, return "n/a".

Existing Ontology Tags (Reference):
{tags}

Text: {text}
"""

RETRIEVAL_PROMPT = """
You are an AI assistant equipped with a knowledge graph.
Use the following retrieved context to answer the user's query accurately.
If the answer is not contained within the context, acknowledge that you do not have a record of it.
Do not invent information.

<context>\n{compiled_context}\n</context>
"""

_JSON_OBJECT_RE = re.compile(r"{.*}", re.DOTALL)


def format_extraction_prompt(text: str, tags: list[str]) -> str:
    tags_string = ", ".join(tags) if tags else "n/a"
    return EXTRACTION_PROMPT.format(tags=tags_string, text=text)


def format_response(response: str) -> Tuple[List[Tuple[str, str]], str]:
    """Parses the LLM's JSON response into ([(category, tag), ...], summary).

    Each 5W key may map to a single string or a list of strings; both are
    normalized into one (cat, tag) pair per value. Missing keys are skipped.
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


def wrap_notes(text: str, hits: List[RetrievalHit]) -> List[Dict[str, str]]:
    context_blocks = []
    for hit in hits:
        block = f"Source: {hit.path}\nRelevance: {hit.score:.2f}\n\n{hit.content}"
        context_blocks.append(block)

    if context_blocks:
        compiled_context = "\n\n---\n\n".join(context_blocks)
    else:
        compiled_context = "No relevant context found in memory."

    return [{"role": "system", "content": RETRIEVAL_PROMPT.format(compiled_context=compiled_context)},
            {"role": "user", "content": text}]
