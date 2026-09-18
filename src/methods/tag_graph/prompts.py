import json
import re
from typing import Dict, List, Tuple

from .canonical import CATEGORIES
from .models import RetrievalHit
from .util import query_tokens, tag_leaf_tokens

# ==============================================================================
# TagGraph Prompts Architecture:
#
# 1. CANONICAL INGESTION PROMPTS: relocated to:
#    src.methods.tag_graph.ingestion.prompts
#    New code should import from that module directly.
#
# 2. LEGACY COMPATIBILITY SHIMS: re-exported below for backward-compatibility.
#
# 3. NON-INGESTION PROMPTS: baseline extraction and retrieval prompts remain 
#    implemented natively in this module.
# ==============================================================================
from .ingestion.prompts import (
    filter_ontology_for_ingestion,
    select_mapping_ontology,
    format_user_concept_prompt,
    format_assistant_concept_prompt,
    format_concept_mapping_prompt as ingestion_format_concept_mapping_prompt,
    USER_CONCEPT_PROMPT,
    ASSISTANT_CONCEPT_PROMPT,
    CONCEPT_MAPPING_PROMPT,
)


def format_concept_mapping_prompt(
    candidates: list,
    tags: list[str],
    user_text: str = "",
    assistant_text: str = "",
) -> str:
    concept_text = " ".join(str(c.get("content", "")) for c in candidates if isinstance(c, dict))
    rel_parts = [t for t in (user_text.strip(), assistant_text.strip(), concept_text) if t]
    relevance_text = " ".join(rel_parts)
    selection = select_mapping_ontology(relevance_text, tags)
    return ingestion_format_concept_mapping_prompt(candidates, selection=selection)



EXTRACTION_PROMPT = """
Extract memory units from the following interaction into a 5W+Extra structure.

Return strictly valid JSON with the following schema:

```json
{{
  "who": [],
  "what": [],
  "when": [],
  "where": [],
  "why": [],
  "extra": [],
  "summary": ""
}}
```

### Purpose

The goal is to generate retrieval-oriented tags for a memory graph. Tags should help future memory retrieval, clustering, and relationship discovery. Tags are not natural language descriptions.

### Extraction Principles

1. Extract only information explicitly supported by the interaction.
2. Prioritize User Prompt: User statements are the primary source for memory extraction. Extract facts, actions, objects, and concepts stated by the User.
3. Assistant Responses as Context & Recommendations: Assistant turns should be used primarily to resolve references and clarify context. However, do extract specific tools, books, concepts, or recommendations introduced by the assistant if they represent concrete information the user might want to recall later. Avoid extracting generic conversational filler or assistant meta-responses.
4. Do not infer user preferences, beliefs, identity, expertise, goals, employment, education, or long-term interests unless explicitly stated.
5. A user asking about a topic does not imply interest, ownership, expertise, intent, or preference.
6. Prioritize precision over recall. If uncertain, omit the tag.

### Tag Rules

1. Use short, atomic tags.
2. Prefer multiple simple tags over one highly specific tag.
3. Use hierarchical paths whenever possible.
4. Prefer existing ontology tags before creating new ones.
5. Use lowercase only.
6. Use underscores instead of spaces.
7. Prefer singular nouns.
8. Keep hierarchy depth between 1 and 4 levels.
9. Do not encode complete facts into tag names.

### Existing Ontology Tags (Filtered Candidate Subset)

{tags}

{history}

### Current Interaction

<current_user_turn>
{text_user}
</current_user_turn>

<current_assistant_turn>
{text_assistant}
</current_assistant_turn>
"""

RETRIEVAL_PROMPT = """
You are an AI assistant equipped with a knowledge graph.
Use the following retrieved context to answer the user's query accurately.
If the answer is not contained within the context, acknowledge that you do not have a record of it.
Do not invent information.

<context>
{compiled_context}
</context>
"""

_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)


def format_extraction_prompt(user_text: str, assistant_text: str, tags: list[str], history_context: str = "") -> str:
    filtered_tags = filter_ontology_for_ingestion(user_text, assistant_text, tags)
    tags_string = ", ".join(sorted(filtered_tags)) if filtered_tags else "None"
    
    if history_context:
        history_str = f"### Dialog History (For Context Only)\n\n<dialog_history>\n{history_context.strip()}\n</dialog_history>"
    else:
        history_str = ""
        
    return EXTRACTION_PROMPT.format(
        tags=tags_string,
        history=history_str,
        text_user=user_text,
        text_assistant=assistant_text
    )


def format_response(response: str) -> Tuple[List[Tuple[str, str]], str]:
    """Parses the LLM's JSON response into ([(category, tag), ...], summary).

    Each 5W key may map to a single string or a list of strings; both are
    normalized into one (cat, tag) pair per value. Missing keys are skipped.
    """
    data = extract_json(response)

    tags: List[Tuple[str, str]] = []
    # Process 5Ws + 'extra'
    for cat in CATEGORIES + ("extra",):
        raw = data.get(cat)
        if raw is None:
            continue
        values = raw if isinstance(raw, list) else [raw]
        for v in values:
            if not isinstance(v, str):
                continue
            v = v.strip()
            # We don't filter for 'n/a' here because the prompt prohibits it,
            # but we keep it for robustness.
            if v and v.lower() != "n/a":
                tags.append((cat, v))

    summary = data.get("summary", "")
    if not isinstance(summary, str):
        summary = str(summary)

    return tags, summary.strip()


def extract_json(response: str) -> dict:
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
