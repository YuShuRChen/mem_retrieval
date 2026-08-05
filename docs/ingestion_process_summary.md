# TagGraph Ingestion Process Summary

This document provides a detailed walkthrough of the ingestion pipeline in the TagGraph system, covering the 4-pass LLM pipeline architecture, prompt inputs, expected LLM outputs, post-LLM processing, pass-to-pass data transformations, and role/tag assignment mechanisms.

---

## 1. Overview of the Ingestion Pipeline

The TagGraph ingestion pipeline (`FourPassIngestionPipeline` in [`src/methods/tag_graph/ingestion/pipeline.py`](file:///Users/tree/Programming/research/long%20term%20memory/memory_retrieval/src/methods/tag_graph/ingestion/pipeline.py)) processes single user-assistant conversation turns through four sequential LLM passes followed by deterministic Python post-processing:

```
                    Turn Dialogue Input (User Text, Assistant Text, History)
                                             │
                                             ▼
                          ┌──────────────────────────────────────┐
                          │ Pass 1: User Concept Extraction      │
                          └──────────────────┬───────────────────┘
                                             │ User Candidates (u1, u2, ...)
                                             ▼
                          ┌──────────────────────────────────────┐
                          │ Pass 2: Assistant Concept Extraction │ (Skipped if Assistant Text empty)
                          └──────────────────┬───────────────────┘
                                             │ Assistant Candidates (a1, a2, ...)
                                             ▼
                                Merge & Validate Candidates
                                             │
                                    (Candidates Empty?) ────► YES ────► Return Empty Tags
                                             │ NO
                                             ▼
                          ┌──────────────────────────────────────┐
                          │ Pass 3: Concept Mapping              │ (Processed in batches of 8)
                          └──────────────────┬───────────────────┘
                                             │ Proposed Mappings (Candidate + Tag)
                                             ▼
                              Enrich Mappings with Metadata
                                             │
                                             ▼
                          ┌──────────────────────────────────────┐
                          │ Pass 4: Pruning & Canonicalization   │
                          └──────────────────┬───────────────────┘
                                             │ Retained Canonical Mappings
                                             ▼
                    Deterministic Post-Processing & Preference Tag Mirroring
                                             │
                                             ▼
                              Final Categorized Tag Set (5W+Extra)
```

---

## 2. Detailed Breakdown of Passes

### Pass 1: User Concept Extraction (`extract_user_concepts`)

* **Module**: [`src/methods/tag_graph/ingestion/concepts.py`](file:///Users/tree/Programming/research/long%20term%20memory/memory_retrieval/src/methods/tag_graph/ingestion/concepts.py#L86)
* **Role**: **User**. Extracts retrieval-relevant concepts explicitly communicated in the current user turn.

#### Input to LLM Prompt
* **Prompt Template**: `USER_CONCEPT_PROMPT` in [`src/methods/tag_graph/ingestion/prompts.py`](file:///Users/tree/Programming/research/long%20term%20memory/memory_retrieval/src/methods/tag_graph/ingestion/prompts.py#L7)
* **Formatted via**: `format_user_concept_prompt(user_text, history_context)`
* **Variables Provided**:
  * `history_context`: Previous conversation history turns (used only to resolve coreferences/pronouns like "that one" or "yes, I did").
  * `user_text`: Current user utterance text.
* **Allowed Types (12)**: `entity`, `topic`, `fact`, `constraint`, `goal`, `reason`, `preference`, `action`, `event`, `temporal`, `location`, `attribute`.
* **Allowed Categories (6)**: `who`, `what`, `when`, `where`, `why`, `extra`.

#### Output Wanted from LLM
* **Schema**: JSON object containing a `concepts` array:
```json
{
  "concepts": [
    {
      "type": "entity | topic | fact | constraint | goal | reason | preference | action | event | temporal | location | attribute",
      "category": "who | what | when | where | why | extra",
      "content": "Short normalized statement of the concept",
      "evidence": "Exact string phrase copied directly from current user turn"
    }
  ]
}
```

#### Post-LLM Processing & Preparation for Next Pass
1. **Response Validation & Grounding**:
   * Evaluated by `run_grounded_extraction()` in [`src/methods/tag_graph/ingestion/extraction.py`](file:///Users/tree/Programming/research/long%20term%20memory/memory_retrieval/src/methods/tag_graph/ingestion/extraction.py).
   * Verifies that `evidence` is an exact substring/grounded match in `user_text` via `match_evidence()`.
   * Normalizes concept types and 5W+Extra category names.
   * If ungrounded or structurally invalid, attempts repair/retry.
2. **ID Assignment**:
   * Programmatically assigns sequential alphanumeric IDs prefixed with `"u"` (e.g. `u1`, `u2`, `u3`).
   * Output record shape: `{"id": "u1", "type": "...", "category": "...", "content": "...", "evidence": "..."}`.

---

### Pass 2: Assistant Concept Extraction (`extract_assistant_concepts`)

* **Module**: [`src/methods/tag_graph/ingestion/concepts.py`](file:///Users/tree/Programming/research/long%20term%20memory/memory_retrieval/src/methods/tag_graph/ingestion/concepts.py#L111)
* **Role**: **Assistant**. Extracts retrieval-relevant concepts introduced by the assistant response.

#### Input to LLM Prompt
* **Prompt Template**: `ASSISTANT_CONCEPT_PROMPT` in [`src/methods/tag_graph/ingestion/prompts.py`](file:///Users/tree/Programming/research/long%20term%20memory/memory_retrieval/src/methods/tag_graph/ingestion/prompts.py#L297)
* **Formatted via**: `format_assistant_concept_prompt(user_text, assistant_text)`
* **Variables Provided**:
  * `user_text`: Current user turn (used ONLY for reference resolution, not as source text).
  * `assistant_text`: Current assistant turn text.
* **Constraints**: Hard cap of max 12 concepts (`ASSISTANT_CONCEPT_LIMIT = 12`).
* **Allowed Types (18)**: `entity`, `topic`, `fact`, `constraint`, `goal`, `reason`, `action`, `event`, `temporal`, `location`, `attribute`, `recommendation`, `solution_step`, `explanation`, `comparison`, `conclusion`, `reference`, `claim`. (Note: `preference` is excluded).
* **Allowed Categories (6)**: `who`, `what`, `when`, `where`, `why`, `extra`.

#### Output Wanted from LLM
* **Schema**: JSON object containing a `concepts` array:
```json
{
  "concepts": [
    {
      "type": "recommendation | solution_step | explanation | claim | ...",
      "category": "who | what | when | where | why | extra",
      "content": "Short normalized statement of concept",
      "evidence": "Exact string phrase copied directly from current assistant turn"
    }
  ]
}
```

#### Post-LLM Processing & Preparation for Next Pass
1. **Speaker Grounding Check**:
   * Grounding is strictly enforced against `assistant_text`. If evidence matches only `user_text`, it is rejected as wrong-speaker evidence.
2. **ID Assignment & Merging**:
   * Programmatically assigns sequential IDs prefixed with `"a"` (e.g. `a1`, `a2`).
   * **Candidates Assembly**: Combines user candidates and assistant candidates into a single flat list: `candidates = user_concepts + assistant_concepts`.
   * If `candidates` is empty, Passes 3 and 4 are skipped entirely.

---

### Pass 3: Concept Mapping (`map_concepts`)

* **Module**: [`src/methods/tag_graph/ingestion/mapping.py`](file:///Users/tree/Programming/research/long%20term%20memory/memory_retrieval/src/methods/tag_graph/ingestion/mapping.py#L59)
* **Role**: **Mapper**. Maps candidate concepts to structured hierarchical ontology tags.

#### Input to LLM Prompt
* **Prompt Template**: `CONCEPT_MAPPING_PROMPT` in [`src/methods/tag_graph/ingestion/prompts.py`](file:///Users/tree/Programming/research/long%20term%20memory/memory_retrieval/src/methods/tag_graph/ingestion/prompts.py#L539)
* **Batching**: Candidates are split into independent batches of up to 8 candidates (`MAPPING_BATCH_SIZE = 8`).
* **Formatted via**: `format_concept_mapping_prompt(batch, current_tags, user_text, assistant_text)`
* **Variables Provided**:
  * `candidates`: JSON array of candidates in batch with fields `[{"id": "u1", "type": "...", "category": "...", "content": "..."}]`. (Evidence is stripped to keep prompt focused).
  * `tags`: Relevant subset of existing ontology tags selected by `filter_ontology_for_ingestion()` (up to 48 tags max).
  * `user_text` & `assistant_text`: Conversation turn text context.

#### Output Wanted from LLM
* **Schema**: JSON object containing a `mappings` array:
```json
{
  "mappings": [
    {
      "candidate_id": "u1",
      "tag": "activity/running"
    }
  ]
}
```
* **Rules**:
  * Must map every `candidate_id` in the batch exactly once.
  * Tag path must have 2 to 4 slash-separated components (e.g., `activity/running`, `constraint/boat_capacity_one`).
  * Tag must be lowercase, underscore-separated, without leading `#` or category prefixes (e.g., no `what/activity/running`).

#### Post-LLM Processing & Preparation for Next Pass
1. **Validation**:
   * Executed by `validate_mapping_response_generator(batch)` in [`src/methods/tag_graph/ingestion/validation.py`](file:///Users/tree/Programming/research/long%20term%20memory/memory_retrieval/src/methods/tag_graph/ingestion/validation.py).
   * Verifies candidate coverage and tag format syntax.
2. **Mapping Enrichment (`enrich_mappings`)**:
   * Joins LLM mapping outputs back with candidate metadata:
```python
proposed_mapping = {
    "candidate_id": candidate_id,
    "candidate_content": candidate_content,
    "candidate_type": candidate_type,
    "category": candidate_category,
    "tag": mapped_tag,
    # "is_preference": True (if candidate_type == "preference")
}
```

---

### Pass 4: Pruning & Canonicalization (`prune_mappings`)

* **Module**: [`src/methods/tag_graph/ingestion/pruning.py`](file:///Users/tree/Programming/research/long%20term%20memory/memory_retrieval/src/methods/tag_graph/ingestion/pruning.py#L55)
* **Role**: **Pruner/Consolidator**. Consolidates proposed tags, merges exact duplicates/synonyms, and aligns with canonical ontology paths.

#### Input to LLM Prompt
* **Prompt Template**: `PRUNING_PROMPT` in [`src/methods/tag_graph/ingestion/prompts.py`](file:///Users/tree/Programming/research/long%20term%20memory/memory_retrieval/src/methods/tag_graph/ingestion/prompts.py#L769)
* **Formatted via**: `format_pruning_prompt(proposed_mappings, current_tags)`
* **Variables Provided**:
  * `proposed_mappings`: JSON list of compact proposed mappings: `[{"candidate_id": "u1", "candidate_type": "entity", "tag": "activity/running"}]`.
  * `tags`: Relevant existing ontology tags selected by `filter_ontology_for_pruning()` (up to 64 tags max).

#### Output Wanted from LLM
* **Schema**: JSON object mapping canonical tag string keys to arrays of candidate IDs:
```json
{
  "mappings": {
    "activity/running": ["u1", "a1"],
    "software/postgresql": ["u2"]
  }
}
```
* **Rules**:
  * Every input `candidate_id` must appear **exactly once** across all candidate ID lists in the value arrays.
  * Merges synonymous proposed tags under a single canonical tag key.

#### Post-LLM Processing & Final Tag Generation
1. **Partition Validation**:
   * Verifies that candidate IDs form a strict partition over all input candidate IDs.
2. **Tag Categorization (`categorize_retained_mappings`)**:
   * Maps each retained tag to the 5W+Extra category of its underlying candidate(s):
```python
pruned_tags = {
    "who": [...], "what": [...], "when": [...],
    "where": [...], "why": [...], "extra": [...]
}
```
3. **Preference Tag Mirroring (`retained_preference_tags`)**:
   * Executed in [`src/methods/tag_graph/ingestion/preference_tags.py`](file:///Users/tree/Programming/research/long%20term%20memory/memory_retrieval/src/methods/tag_graph/ingestion/preference_tags.py).
   * For any retained candidate that had `type == "preference"`, Python programmatically derives a preference retrieval tag:
     `tag` -> `preference/<tag>` (e.g. `activity/running` -> `preference/activity/running`).
   * Appends these derived preference tags to the `"extra"` category.
4. **Final Structural Validation (`validate_extraction`)**:
   * Validates final flat dictionary of categorized tags and returns `TurnIngestionResult`.

---

## 3. Pass-by-Pass Data Flow Summary Table

| Pass | Stage Name | LLM Input Context | Expected LLM Output JSON Schema | Post-LLM Transformations |
| :--- | :--- | :--- | :--- | :--- |
| **Pass 1** | User Concept Extraction | `user_text` + `history_context` | `{"concepts": [{"type", "category", "content", "evidence"}]}` | Evidence grounding check against `user_text`; assign `u1..uN` IDs |
| **Pass 2** | Assistant Concept Extraction | `assistant_text` + `user_text` | `{"concepts": [{"type", "category", "content", "evidence"}]}` | Grounding check against `assistant_text`; assign `a1..aN` IDs; merge with user candidates |
| **Pass 3** | Concept Mapping | Candidate batches (max 8) + filtered ontology tags | `{"mappings": [{"candidate_id", "tag"}]}` | Validate coverage; join candidate category & type into `proposed_mappings` |
| **Pass 4** | Pruning & Canonicalization | `proposed_mappings` + filtered ontology tags | `{"mappings": {"<tag>": ["<candidate_id>"]}}` | Partition validation; map back to 5W categories; mirror `preference/...` tags in `extra` |

---

## 4. Role Division & Tag Categorization Mechanisms

### A. Speaker Roles Across Passes
* **Pass 1 (User Role)**: Extracts concepts exclusively from the user. Concepts reflect user intent, preferences, constraints, goals, and facts. Assigned `"u"` IDs.
* **Pass 2 (Assistant Role)**: Extracts concepts introduced by the assistant. Grounding strictly checks `assistant_text`. Assigned `"a"` IDs.

### B. 5W+Extra Category Roles
Every concept is assigned one 5W+Extra category in Pass 1 or Pass 2 based on its semantic function:
* **`who`**: People, organizations, social agents, characters, roles.
* **`what`**: Topics, objects, products, software, actions, events, facts, methods.
* **`when`**: Dates, times, durations, frequencies, deadlines.
* **`where`**: Physical locations, regions, platforms, environments.
* **`why`**: Goals, purposes, motivations, causes, reasons.
* **`extra`**: Qualifications, metadata, attributes, assistant self-claims, preference index mirrors.

The category assigned during extraction is preserved throughout Passes 3 & 4 and determines the final dictionary bucket of the tag.

### C. Special Tag Handling (Preferences & Assistant Claims)

1. **User Preferences**:
   * **Pass 1**: User turn containing a durable preference is extracted with `type: "preference"`.
   * **Pass 3**: LLM maps the concept to a standard **semantic base tag** (e.g. `preference` for concise answers -> `style/concise_answers`, NOT `preference/style/concise_answers`).
   * **Pass 4**: LLM retains or consolidates the base tag.
   * **Post-Pass 4 (Python)**: `retained_preference_tags()` inspects candidate type. If `type == "preference"`, Python programmatically generates `preference/<base_tag>` (e.g. `preference/style/concise_answers`) and injects it into the `"extra"` tag category.

2. **Assistant Self-Claims**:
   * **Pass 2**: Assistant self-evaluations (e.g., claiming a solution is safe or optimal) are extracted with `type: "claim"` and `category: "extra"`.
   * **Pass 3 & 4**: LLM maps assistant claims to tag paths structured as `claim/assistant/<specific_claim>` (e.g. `claim/assistant/solution_safe`).
