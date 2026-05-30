import json
import re
from typing import Dict, List, Tuple

from .canonical import CATEGORIES
from .models import RetrievalHit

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
2. Do not infer user preferences, beliefs, identity, expertise, goals, employment, education, or long-term interests unless explicitly stated.
3. A user asking about a topic does not imply interest, ownership, expertise, intent, or preference.
4. Explicit user facts may be extracted even when they are not the primary topic of the interaction, provided they could be useful for future retrieval.
5. User statements are the primary source for memory extraction.
6. Assistant responses may be used only to clarify the topic being discussed.
7. Do not extract facts that appear only in the assistant response.
8. Extract the topics discussed in the interaction, even when they are not user facts.
9. Prioritize precision over recall. If uncertain, omit the tag.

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

Good:

```text
career/software_engineering
specialization/backend
programming/python
company/google
```

Bad:

```text
user_is_a_backend_python_engineer_at_google
```

### 5W Definitions

#### who

People, organizations, teams, identities, or actors explicitly mentioned.

Examples:

```text
user
person/john_smith
company/google
organization/openai
```

#### what

Topics, activities, projects, products, domains, concepts, technologies, events, or subjects discussed.

Examples:

```text
programming/python
project/openclaw
career/software_engineering
hobby/photography
```

If multiple distinct topics are discussed, include multiple tags.

#### when

Explicit dates, time periods, ages, timelines, schedules, or temporal references.

Examples:

```text
year/2026
month/may
time/childhood
```

#### where

Explicit locations, regions, countries, cities, workplaces, or geographic references.

Examples:

```text
country/japan
city/san_diego
location/home
```

#### why

Explicit motivations, reasons, goals, intentions, or causes stated in the interaction.

Examples:

```text
goal/career_growth
reason/cost_saving
motivation/learning
```

Only include motivations that are directly stated.

#### extra

Specific factual details, attributes, qualifications, possessions, preferences, characteristics, or background information explicitly stated by the user that do not naturally belong in the other 5W categories.

Examples:

```text
degree/business_administration
language/japanese
pet/cat
device/keychron_q1
```

### Summary

Write a single sentence describing the interaction.

Requirements:

* Describe what was discussed.
* Do not infer user traits.
* Do not invent facts.
* Keep under 30 words.

Good:

```text
The interaction discussed Rust programming and its learning curve.
```

Bad:

```text
The user is interested in becoming a Rust developer.
```

### Empty Categories

If a category has no valid tags, return an empty array:

```json
{{
  "who": [],
  "what": [],
  "when": [],
  "where": [],
  "why": [],
  "extra": []
}}
```

Do not use null.
Do not use "n/a".

### Existing Ontology Tags

{tags}

### Interaction

User:
{text_user}

Assistant:
{text_assistant}
"""

RETRIEVAL_PROMPT = """
You are an AI assistant equipped with a knowledge graph.
Use the following retrieved context to answer the user's query accurately.
If the answer is not contained within the context, acknowledge that you do not have a record of it.
Do not invent information.

<context>\n{compiled_context}\n</context>
"""

_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)


def format_extraction_prompt(user_text: str, assistant_text: str, tags: list[str]) -> str:
    tags_string = ", ".join(tags) if tags else "None"
    return EXTRACTION_PROMPT.format(tags=tags_string, text_user=user_text, text_assistant=assistant_text)


def format_response(response: str) -> Tuple[List[Tuple[str, str]], str]:
    """Parses the LLM's JSON response into ([(category, tag), ...], summary).

    Each 5W key may map to a single string or a list of strings; both are
    normalized into one (cat, tag) pair per value. Missing keys are skipped.
    """
    data = _extract_json(response)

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
