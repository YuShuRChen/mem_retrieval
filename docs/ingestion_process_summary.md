# TagGraph Ingestion Process & Design Summary

This document provides a comprehensive technical walkthrough of the **TagGraph Ingestion Pipeline** (`FourPassIngestionPipeline` in [`src/methods/tag_graph/ingestion/pipeline.py`](file:///Users/tree/Programming/research/long%20term%20memory/memory_retrieval/src/methods/tag_graph/ingestion/pipeline.py)), detailing its architectural design, prompt structures, candidate transformations, deterministic fact integrations, preference tag mirroring, alias derivation, error recovery / deferred retry mechanisms, and evolution since commit `3f5a5c0`.

---

## 1. Overview of the Ingestion Pipeline

The TagGraph ingestion system processes user-assistant conversation turns into structured, queryable 5W+Extra taxonomy tags (`who`, `what`, `when`, `where`, `why`, `extra`). It combines a **4-pass LLM pipeline** with **deterministic pattern extraction**, **provenance tracking**, **preference tag mirroring**, and **alias generation**.

```
                   Turn Dialogue Input (User Text, Assistant Text, Context History)
                                            │
                                            ▼
                         ┌──────────────────────────────────────┐
                         │ Pass 1: User Concept Extraction      │ (LLM Grounded Extraction)
                         └──────────────────┬───────────────────┘
                                            │ User Candidates (u1, u2, ...)
                                            ▼
                         ┌──────────────────────────────────────┐
                         │ Pass 2: Assistant Concept Extraction │ (LLM Grounded Extraction; Skipped if empty)
                         └──────────────────┬───────────────────┘
                                            │ Assistant Candidates (a1, a2, ...)
                                            ▼
                    ┌────────────────────────────────────────────────┐
                    │ Deterministic Fact Extraction & Candidate Merge│ (RegEx / Rule-based Fact Ingestion)
                    └───────────────────────┬────────────────────────┘
                                            │ Merged Candidates + Provenance
                                            ▼
                               (Candidates Empty?) ────► YES ────► Return Empty Tags
                                            │ NO
                                            ▼
                         ┌──────────────────────────────────────┐
                         │ Pass 3: Concept Mapping              │ (Processed in candidate batches of 8)
                         └──────────────────┬───────────────────┘
                                            │ Proposed Mappings (Candidate ID + Tag)
                                            ▼
                             Enrich Mappings with Metadata
                                            │
                                            ▼
                          ┌──────────────────────────────────────────┐
                          │ Pass 4: Canonicalization & Consolidation │ (LLM Consolidation & Deduplication)
                          └────────────────────┬─────────────────────┘
                                            │ Retained Canonical Mappings
                                            ▼
               Deterministic Post-Processing & Preference Tag Mirroring
                                            │
                                            ├─► Preference Tag Mirroring (tag -> preference/<tag>)
                                            ├─► Concept Alias Derivation (derive_turn_aliases)
                                            └─► Preservation Audit (audit_turn_preservation)
                                            │
                                            ▼
                             Final Categorized Tag Set (5W+Extra)
```

### Known LongMemEval-S-cleaned duplicate-session failures

The pinned `longmemeval_s_cleaned` source contains thirteen cases in which one
session ID and its conversation content are duplicated at two different
timestamps:

| Case ID | Duplicate session ID | First timestamp | Second timestamp |
| :--- | :--- | :--- | :--- |
| `58bf7951` | `07b7a667_1` | 2023-05-23 23:54 | 2023-05-29 13:56 |
| `1e043500` | `d5d1f9c4` | 2023-05-21 11:42 | 2023-05-24 06:24 |
| `001be529` | `sharegpt_SYbLHTK_0` | 2023-05-25 12:40 | 2023-05-30 04:52 |
| `d23cf73b` | `334ab2f1` | 2023-05-26 12:34 | 2023-05-27 12:59 |
| `caf03d32` | `sharegpt_YCfhENU_0` | 2023-05-23 05:09 | 2023-05-24 05:53 |
| `91b15a6e` | `sharegpt_fgnzLtE_0` | 2023-05-21 08:40 | 2023-05-22 00:50 |
| `078150f1` | `sharegpt_z7Ogy29_0` | 2023-05-22 17:27 | 2023-05-28 07:12 |
| `gpt4_4929293b` | `sharegpt_81riySf_0` | 2023-04-12 05:52 | 2023-04-30 18:46 |
| `gpt4_76048e76` | `8fcaf3a9_2` | 2023-03-10 13:21 | 2023-03-10 17:38 |
| `gpt4_c27434e8_abs` | `8c64ce26_3` | 2023-05-23 05:34 | 2023-05-23 09:46 |
| `18bc8abd` | `sharegpt_vyHqfrX_0` | 2023-04-10 11:41 | 2023-06-26 16:08 |
| `c7dc5443` | `6b8e8bb3_1` | 2023-06-10 02:11 | 2023-07-10 19:09 |
| `1d4da289` | `sharegpt_qktLFWS_21` | 2023-05-20 00:48 | 2023-05-29 02:12 |

The historical positional-v6 adapter derived a turn identity from only the
session ID and turn number. Both occurrences therefore resolved to the same
decision-audit sidecar even though their notes had different date/ordinal
prefixes, producing deterministic `Note prefix mismatch` failures.

The corrected `role_aware_messages_v2` adapter preserves recorded message
roles and assigns occurrence-aware durable interaction identities. Corrected
runs use a separate output root and regenerate all 500 cases; they must not be
mixed with the historical positional corpus.

---

## 2. Detailed Breakdown of Pipeline Passes & Components

### Pass 1: User Concept Extraction (`extract_user_concepts`)

* **Module**: [`src/methods/tag_graph/ingestion/concepts.py`](file:///Users/tree/Programming/research/long%20term%20memory/memory_retrieval/src/methods/tag_graph/ingestion/concepts.py#L86)
* **Role**: User Concept Extractor. Identifies retrieval-relevant memory concepts explicitly stated in the current user turn.

#### Input & Prompt Structure
* **Prompt Template**: `USER_CONCEPT_PROMPT` in [`src/methods/tag_graph/ingestion/prompts.py`](file:///Users/tree/Programming/research/long%20term%20memory/memory_retrieval/src/methods/tag_graph/ingestion/prompts.py#L7)
* **Formatted via**: `format_user_concept_prompt(user_text, history_context)`
* **Variables Provided**:
  * `history_context`: Previous dialogue context (used strictly for resolving coreferences/pronouns like "that project" or "yes, I live there").
  * `user_text`: Current user turn text.
* **Allowed Types (12)**: `entity`, `topic`, `fact`, `constraint`, `goal`, `reason`, `preference`, `action`, `event`, `temporal`, `location`, `attribute`.
* **Allowed Categories (6)**: `who`, `what`, `when`, `where`, `why`, `extra`.

#### Output JSON Schema
```json
{
  "concepts": [
    {
      "type": "entity | topic | fact | constraint | goal | reason | preference | action | event | temporal | location | attribute",
      "category": "who | what | when | where | why | extra",
      "content": "Normalized concept description",
      "evidence": "Exact string phrase copied directly from current user turn"
    }
  ]
}
```

#### Post-LLM Processing & Validation
1. **Single Contiguous Grounding Verification**: `match_evidence()` in [`src/methods/tag_graph/ingestion/evidence.py`](file:///Users/tree/Programming/research/long%20term%20memory/memory_retrieval/src/methods/tag_graph/ingestion/evidence.py) (`evidence_match_v5`) validates that `evidence` corresponds to exactly one contiguous span in the designated source text. Ellipsis wildcard stitching across distant source fragments is prohibited (`EvidenceStatus.NONCONTIGUOUS`), triggering targeted evidence-only LLM repair. Known export UI suffixes may form a boundary, but pagination text never forms an artificial boundary inside an alphanumeric token.
2. **ID Assignment**: Alphanumeric IDs prefixed with `"u"` (e.g. `u1`, `u2`) or `"a"` (e.g. `a1`, `a2`) are programmatically assigned.

#### Deferred design: source-reference evidence

The frozen v6 schema asks the model to copy one contiguous evidence string.
A future ingestion version may instead segment each source turn into stable,
addressable spans (for example paragraphs, sentences, list items, and whole
list blocks) and ask the model to return source references. Python would
resolve those references to exact character ranges. Multiple noncontiguous
spans would remain separate rather than being rendered as a synthetic quote
joined by `...` or `…`. A literal ellipsis that actually occurs in the source
would remain ordinary source text.

This would jointly address long-list compression and model-generated omission
ellipses while keeping grounding deterministic. It is intentionally deferred:
adopting source references changes the extraction and evidence schema and
would make a targeted recovery inconsistent with notes already produced by
the frozen v6 run.

For schema-compatible v6 recovery, an invalid ellipsis-bearing candidate may
instead enter a narrow bounded-span reconstruction path. The candidate's
semantic content and aggregate granularity remain unchanged. Python splits a
model-added omission ellipsis into literal fragments, requires unique ordered
matches inside one source turn and one coherent structural block, and expands
the evidence to the complete exact source substring from the first matched
fragment through the last. A numbered or bulleted list may therefore remain
one aggregate concept whose exact evidence range covers the list. The
reconstructed candidate is accepted only after ordinary exact grounding and
a repair-only binary semantic support check over the complete range. That
check receives the unchanged aggregate content and reconstructed exact source
range and may return only `supported` or `unsupported`; it cannot rewrite,
split, or broaden the concept. Matching endpoints alone is not sufficient.
Ambiguous matches, crossed structural boundaries, reordered fragments, or
unsupported aggregate content remain rejected and enter the ordinary repair
path. The accepted candidate stores the complete reconstructed source range
in its ordinary `evidence` field. Recovery diagnostics preserve the original
abbreviated evidence, matched fragment offsets, reconstruction decision, and
support verdict. Stored note bodies remain unchanged because they already
contain the complete source conversation; evidence is retained in the
extraction cache/artifact rather than duplicated into the note body. The
expanded range supports the aggregate candidate only; it must not cause the
deterministic structured-fact backstop to promote every number or date in the
omitted interior as a separate candidate. Such a repair is marked as an
aggregate-range reconstruction and excluded from that detail-expansion path.
The persisted `content`/`evidence` schema and strict single-contiguous-span
invariant therefore remain unchanged.

#### Exact no-content source artifacts

Before a Pass 1 or Pass 2 provider call, repair policy v10 checks whether the
complete source, after removing surrounding whitespace only, is exactly one of
three known no-content forms:

| Complete source | Deterministic non-memory label |
| --- | --- |
| `...` | `closing_or_filler` |
| `EmptyMarkdownContent` | `format_or_navigation_language` |
| `[No response, as the conversation has ended]` | `closing_or_filler` |

A match produces a grounded `SUCCESS_EMPTY` result without an LLM call. The
source remains verbatim in the stored note, the decision is recorded as
`known_empty_source_artifact`, and the other speaker pass proceeds normally.
The rule does not consult case IDs, benchmark names, model names, questions,
answers, or retrieval results. A listed string embedded inside a longer source
does not match. Empty model output for every other source remains invalid.


---

### Pass 2: Assistant Concept Extraction (`extract_assistant_concepts`)

* **Module**: [`src/methods/tag_graph/ingestion/concepts.py`](file:///Users/tree/Programming/research/long%20term%20memory/memory_retrieval/src/methods/tag_graph/ingestion/concepts.py#L111)
* **Role**: Assistant Concept Extractor. Identifies facts, recommendations, or claims introduced by the assistant response. (Skipped if assistant response is empty).

#### Input & Prompt Structure
* **Prompt Template**: `ASSISTANT_CONCEPT_PROMPT` in [`src/methods/tag_graph/ingestion/prompts.py`](file:///Users/tree/Programming/research/long%20term%20memory/memory_retrieval/src/methods/tag_graph/ingestion/prompts.py#L297)
* **Formatted via**: `format_assistant_concept_prompt(user_text, assistant_text)`
* **Variables Provided**: `user_text` (for reference context), `assistant_text`.
* **Constraints**: No fixed concept-count cap. Grounded, independently useful
  concepts are retained; compactness and deduplication are enforced by the
  extraction contract rather than silent truncation.
* **Allowed Types (18)**: `entity`, `topic`, `fact`, `constraint`, `goal`, `reason`, `action`, `event`, `temporal`, `location`, `attribute`, `recommendation`, `solution_step`, `explanation`, `comparison`, `conclusion`, `reference`, `claim`. (`preference` is excluded).

#### Post-LLM Processing & Validation
1. **Grounding Verification**: Evidence is verified strictly against `assistant_text`. Match failures against user text are rejected to avoid wrong-speaker attribution.
2. **ID Assignment**: Alphanumeric IDs prefixed with `"a"` (e.g. `a1`, `a2`) are programmatically assigned.

---

### Deterministic Fact Extraction, Relevance Gating & Merging

* **Modules**:
  * [`src/methods/tag_graph/ingestion/structured_facts.py`](file:///Users/tree/Programming/research/long%20term%20memory/memory_retrieval/src/methods/tag_graph/ingestion/structured_facts.py)
  * [`src/methods/tag_graph/ingestion/structured_extraction.py`](file:///Users/tree/Programming/research/long%20term%20memory/memory_retrieval/src/methods/tag_graph/ingestion/structured_extraction.py)
  * [`src/methods/tag_graph/ingestion/structured_fact_gating.py`](file:///Users/tree/Programming/research/long%20term%20memory/memory_retrieval/src/methods/tag_graph/ingestion/structured_fact_gating.py)
  * [`src/methods/tag_graph/ingestion/structured_candidates.py`](file:///Users/tree/Programming/research/long%20term%20memory/memory_retrieval/src/methods/tag_graph/ingestion/structured_candidates.py)
  * [`src/methods/tag_graph/ingestion/candidate_dedup.py`](file:///Users/tree/Programming/research/long%20term%20memory/memory_retrieval/src/methods/tag_graph/ingestion/candidate_dedup.py)

#### Core Invariant & Guiding Principles
> **1. Pass 1/2 remain the only components allowed to decide whether a part of the turn is memory-worthy. Deterministic structured extraction may recover explicit details only from evidence spans that Pass 1/2 already selected. It must never create a new memory-worthy concept from text the LLM did not select.**
> **2. Total, Lossless, Representation-Only Extraction:** For arbitrary source text, structured extraction must never fail the ingestion turn and must never alter a source value to make it fit the schema. If a value can be represented faithfully (preserving sign, magnitude, currency, date, unit), preserve it exactly; if it cannot, skip that match safely.

#### Workflow
1. **Total Deterministic Rule Detection (`extract_structured_facts`)**: Runs safe, total pattern matching over `user_text` and `assistant_text` for explicit numbers, dates, durations, frequencies, or currencies via `_try_build_fact()` (catching `(ValueError, ArithmeticError, OverflowError)`). Negative numeric lookbehinds ensure negative forms (e.g., `-3 houses`) are not mutated into positive candidates. Validates real calendar dates (`datetime.date`), enforces strict 12-hour clock validation (`1 <= hour <= 12` when meridiem `am`/`pm` is present) and 24-hour clock validation (`0 <= hour <= 23` without meridiem), supports percentages (`%`, `percent`, `per cent`, `150%`, `0%`), and permits zero where structurally valid.

2. **Relevance Gating (`gate_structured_facts`)**: Each detected fact is gated against LLM-selected candidate evidence spans for that same speaker. A fact is promoted to `eligible` **IFF** its character span `[fact.start, fact.end]` is strictly contained within at least one grounded evidence span selected by Pass 1 or Pass 2. Facts outside LLM evidence or turns with empty Pass 1/2 extractions are marked as `suppressed` (`no_selected_evidence` / `outside_selected_evidence`).
3. **Candidate Conversion**: Converts ONLY `eligible` structured facts into deterministic candidates (`structured_facts_to_candidates(eligible_facts)`).
4. **Merging & Deduplication**: `merge_structured_candidates()` merges LLM-extracted concepts with eligible deterministic candidates, resolving content overlaps while building provenance maps and recording merge diagnostics.
5. **Combined Candidates**: Formulates the unified candidate array passed to Pass 3. If empty (e.g. Pass 1/2 empty), Passes 3 and 4 are safely skipped (`has_memory_worthy_content = False`).



---

### Pass 3: Concept Mapping (`map_concepts`)

* **Module**: [`src/methods/tag_graph/ingestion/mapping.py`](file:///Users/tree/Programming/research/long%20term%20memory/memory_retrieval/src/methods/tag_graph/ingestion/mapping.py#L59)
* **Role**: Concept Mapper. Maps candidate concepts into 2-to-4 level hierarchical taxonomy tag paths (e.g., `activity/running`, `technology/database/postgresql`).

#### Input & Prompt Structure
* **Prompt Template**: `CONCEPT_MAPPING_PROMPT` in [`src/methods/tag_graph/ingestion/prompts.py`](file:///Users/tree/Programming/research/long%20term%20memory/memory_retrieval/src/methods/tag_graph/ingestion/prompts.py#L539)
* **Candidate Batching**: Input candidates are split into independent batches of up to 8 (`MAPPING_BATCH_SIZE = 8`) to maintain high precision and prevent context overflow.
* **Variables Provided**: `batch` candidates (evidence omitted to focus model), filtered existing ontology tags (up to 48 tags max), `user_text`, `assistant_text`.
* **Ontology Selection Identity**: Existing-path selection uses the shared tag comparison tokenizer. Progressive comparison forms are intentionally available during ingestion (for example, `existing` contributes both `existing` and `exist`). Therefore retrieval-token refactors are not assumed to be orthogonal to ingestion. This accepted behavior is recorded as `mapping_ontology_selection_v2` in the ingestion manifest policy versions.

#### Expected Output Schema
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

#### Single-Source Preference Authority & Validation Invariants
> **Pass 1 is the exclusive semantic authority allowed to classify a concept as a `preference`.** Pass 3 and Pass 4 map and consolidate base semantic tags but must never infer preference status or mutate candidate types.
> - If Pass 3 or Pass 4 emits a reserved `preference/` tag prefix for an originating candidate (or candidate group) with `type != "preference"`, validation fails (`StructuralResponseError`) to trigger prompt repair/retry.
> - If the originating candidate is `type == "preference"`, the `preference/` prefix is safely stripped as a formatting normalization to the base tag.
> - Python never infers or stores free-floating `is_preference` booleans on mappings; `enrich_mappings` guarantees `proposed_mapping["candidate_type"] == candidate["type"]`.

#### Mapping Enrichment (`enrich_mappings`)
Combines raw tag mapping output strictly preserving Pass 1/2 candidate types:
```python
proposed_mapping = {
    "candidate_id": candidate_id,
    "candidate_content": candidate_content,
    "candidate_type": candidate_type,  # strictly preserved from Pass 1/2
    "category": candidate_category,
    "tag": mapped_tag,
}
```

---

### Pass 4: Canonicalization & Consolidation (`prune_mappings`)

* **Module**: [`src/methods/tag_graph/ingestion/pruning.py`](file:///Users/tree/Programming/research/long%20term%20memory/memory_retrieval/src/methods/tag_graph/ingestion/pruning.py#L55)
* **Role**: Canonicalizer & Consolidation Engine. Judges semantic equivalence and consolidates synonymous tags across candidates. Every supplied candidate ID must survive exactly once (no candidate removal). Retains legacy module and function names (`pruning.py`, `prune_mappings()`) for codebase compatibility.

#### Input & Prompt Structure
* **Prompt Template**: `PRUNING_PROMPT` in [`src/methods/tag_graph/ingestion/prompts.py`](file:///Users/tree/Programming/research/long%20term%20memory/memory_retrieval/src/methods/tag_graph/ingestion/prompts.py#L769)
* **Variables Provided**: `proposed_mappings` array, filtered existing ontology tags (up to 64 tags max).

#### Expected Output Schema
```json
{
  "mappings": {
    "activity/running": ["u1", "a1"],
    "software/postgresql": ["u2"]
  }
}
```

#### Post-Processing Rules & Preference Tag Mirroring
1. **Partition Validation**: Ensures candidate IDs in value arrays form a strict partition of original candidate IDs.
2. **Category Assignment**: Each retained canonical tag is assigned to the 5W+Extra category of its underlying candidate(s).
3. **Preference Tag Mirroring (`retained_preference_tags`)**:
   * Module: [`src/methods/tag_graph/ingestion/preference_tags.py`](file:///Users/tree/Programming/research/long%20term%20memory/memory_retrieval/src/methods/tag_graph/ingestion/preference_tags.py)
   * Any retained mapping referencing at least one originating candidate with `type == "preference"` automatically generates a mirrored retrieval tag:
     `tag` ──► `preference/<tag>` (e.g., `style/concise` ──► `preference/style/concise`).
   * Appends these mirrored preference tags into the `"extra"` tag category list. Non-preference candidate groups (`type != "preference"`) never generate preference mirrors.

4. **Turn Aliases Derivation (`derive_turn_aliases`)**:
   * Module: [`src/methods/tag_graph/ingestion/aliases.py`](file:///Users/tree/Programming/research/long%20term%20memory/memory_retrieval/src/methods/tag_graph/ingestion/aliases.py)
   * Generates exact concept aliases and entity lookup variants for downstream TagGraph indexing.
5. **Preservation Audit (`audit_turn_preservation`)**:
   * Module: [`src/methods/tag_graph/ingestion/structured_preservation.py`](file:///Users/tree/Programming/research/long%20term%20memory/memory_retrieval/src/methods/tag_graph/ingestion/structured_preservation.py)
   * Audits whether deterministic structured facts identified prior to Pass 3 were successfully preserved in the final retained tag mappings.

---

## 3. Data Flow Summary Table

| Stage | Module | LLM Input Context | Output JSON / Structure | Key Post-LLM Processing |
| :--- | :--- | :--- | :--- | :--- |
| **Pass 1: User Concepts** | `concepts.py` | `user_text` + `history_context` | `{"concepts": [{"type", "category", "content", "evidence"}]}` | String grounding in `user_text`; assign `u1..uN` IDs |
| **Pass 2: Assistant Concepts** | `concepts.py` | `assistant_text` + `user_text` | `{"concepts": [{"type", "category", "content", "evidence"}]}` | String grounding in `assistant_text`; assign `a1..aN` IDs |
| **Deterministic Facts** | `structured_extraction.py` | Turn dialogue text | `Tuple[StructuredFact, ...]` | Detect structured facts → gate to Pass-1/2-selected evidence → fixed fact/what or temporal/when conversion → strict merge/deduplication |
| **Pass 3: Concept Mapping** | `mapping.py` | Batched candidates (max 8) + ontology | `{"mappings": [{"candidate_id", "tag"}]}` | Coverage validation; enrich mappings with candidate category & type |
| **Pass 4: Canonicalization & Consolidation** | `pruning.py` | `proposed_mappings` + ontology | `{"mappings": {"<tag>": ["<candidate_id>"]}}` | Canonical tag partition check; categorize tags into 5W+Extra buckets (retains `pruning.py` / `prune_mappings()` as legacy code names) |
| **Pass 4: Group Resolution** | `group_resolution.py` | Focused group prompts + ontology | `{"resolutions": [{…}]}` | Validate response; extract final tags; persist sidecar-before-storage |
| **Post-Processing** | `pipeline.py` | Retained mappings + candidate metadata | `TurnIngestionResult` | Mirror `preference/...` tags; derive turn aliases; run preservation audit |

---

## 4. Deferred Ingestion Retry System & Error Handling

The evaluation framework incorporates an opt-in **Deferred Ingestion Retry System** ([`src/ingestion/deferred_runtime.py`](file:///Users/tree/Programming/research/long%20term%20memory/memory_retrieval/src/ingestion/deferred_runtime.py)) to ensure robust execution during large-scale benchmark ingestion.

```
                         Turn Processing Attempt
                                    │
                         (Exception or Validation Error?)
                                    │
                  ┌─────────────────┴─────────────────┐
                  ▼                                   ▼
          Terminal Failure                    Retryable / Transient Error
  (Unrecoverable schema error)           (Rate limit, Timeout, API Error)
                  │                                   │
                  ▼                                   ▼
        Record Terminal Failure               Queue into Deferred Retry List
                                                      │
                                                      ▼
                                       Execute Deferred Retry Rounds
                                      (Configurable rounds & batch size)
```

* **Failure Classification (`IngestionCaseFailure`)**: Categorizes errors into retryable/transient (e.g., API rate limits, HTTP 429/503, network timeouts) vs. terminal failures (hard validation errors, invalid schemas).
* **CLI Options**:
  * `--deferred-retries`: Enable deferred retry queue.
  * `--deferred-retry-rounds N`: Specify max deferred retry rounds (default: 3).
  * `--deferred-retry-batch-size N`: Control concurrent batch size during retry passes.
* **Terminal Progress Reporting**: Live progress output with failure diagnostics, retry round summaries, and pass rate metrics (`src/ingestion/terminal_output.py`).

---

## 5. Pass 4 Similarity Group Resolution

Pass 4 includes a focused group-resolution sub-stage (`group_resolution.py`) that consolidates semantically similar proposed tags using the `GROUP_RESOLUTION_PROMPT` template.

### Pipeline version and prompt manifest

The four-pass pipeline runs under version `four_pass_hierarchical_v6`. The manifest records four prompt hashes keyed exactly as `"user"`, `"assistant"`, `"mapping"`, and `"pruning"`. These keys are verified on resume; a mismatching pipeline version or any key mismatch fails pre-mutation before any provider call is made.

### Current v6 continuation policy

The current ingestion continues as the same v6 experiment: its four primary LLM prompt templates, source rendering, provider, and model contract are unchanged. The continuation includes deterministic evidence-validation and recovery fixes. Existing completed notes are retained; manifests record the current validation-policy versions and any earlier policy in `continuation_history`. This provenance describes the current research run and does not require a full re-ingestion solely because a completed case did not exercise a changed validation path.

### Grouping policy

Similarity groups are built by `build_tag_resolution_groups` using `compare_canonical_tag_pair` as the scorer. A proposed-to-proposed or existing-to-proposed edge is added only when the score is at or above the threshold of 6,000 (GROUP_MATCH_THRESHOLD). Each existing-tag edge requires a matched proposed tag with a score at or above that threshold; an existing tag cannot join the group through connectivity alone. Groups are disjoint connected components of proposed-tag buckets. Candidate content is model evidence, not graph connectivity: high similarity is a signal for the model to evaluate, not authorization to merge automatically. Similarity evidence is discovery-only and cannot itself authorize an automatic merge.

Three deterministic outcomes require no model call:

- `exact_existing` — the one proposed tag exactly matches the one existing alternative (score 10,000).
- `exact_proposed` — multiple candidates share one proposed tag with no existing alternatives.
- `isolated_new` — a single candidate proposes a single new tag with no existing alternatives.

All other groups are ambiguous and require one focused LLM request.

If a valid group cannot fit the configured Pass 4 prompt, output, or context
budget, the pipeline does not retry that unchanged request. It partitions the
group by proposed tag and retains each exact proposed tag with the audited
outcome `capacity_retained_proposed`. This is a lossless recovery path, not a
semantic merge or ordinary deterministic agreement.

### Input schema

Each entry in `proposed_mappings` must contain exactly five fields: `"candidate_id"`, `"candidate_content"`, `"candidate_type"`, `"category"`, and `"tag"`. The group-resolution stage validates this five-field schema before building any groups.

`TagResolutionGroup` carries: `group_key`, `candidate_ids`, `proposed_tags`, `existing_alternatives`, `deterministic_outcome`, `existing_alternatives_omitted`.

`GroupResolutionResult` carries: `mappings`, `metrics`, `cached`.

### Model response schema

The model returns exactly one top-level key: `"resolutions"`. Each item in the list is a partition over the group's candidates and contains exactly: `"candidate_ids"`, `"decision"`, `"tag"`, `"reason"`. No other top-level keys are accepted. A `retain_proposed` tag must originate from a candidate inside its own partition (supplied-path-only rule).

### Reason contract

Reason strings are validated by `_REASON_TOKEN_RE` (`[A-Za-z0-9]+`). For `retain_proposed` decisions the reason must be at least 12 characters and contain at least 3 alphanumeric tokens. For `reuse_existing` decisions the reason must be at least 4 characters and contain at least 1 alphanumeric token. The JSON-encoded reason must not exceed 256 bytes (`GROUP_MAX_REASON_JSON_UTF8_BYTES`). The following generic reason tokens are always rejected: `"different"`, `"more_specific"`, `"new_concept"`, `"no_equivalent"`, `"not_equivalent"`, `"none"`.

### Capacity limits and preflight validation

During group construction, `build_tag_resolution_groups` strictly enforces structural bounds: at most 64 candidates (`GROUP_MAX_CANDIDATES`) and at most 32 proposed paths (`GROUP_MAX_PROPOSED_PATHS`), raising `GroupResolutionError` if either bound is exceeded.

Existing alternatives are bounded to 32 (`GROUP_MAX_EXISTING_PATHS`) deterministically rather than by raising: every exact match (score 10,000) and the single best alternative for each proposed tag are always preserved, remaining capacity is filled by descending score with the canonical tag path as a tie-breaker, and the count of alternatives dropped by this selection is recorded on `existing_alternatives_omitted`. The group's semantic identity (`group_key`) is computed from exactly the alternatives actually supplied, not the full discovered set. `GroupResolutionError` is still raised if the required exact matches and per-proposal representatives alone exceed 32.

The rendered prompt must not exceed 32,768 UTF-8 bytes (`GROUP_MAX_RENDERED_PROMPT_UTF8_BYTES`). The effective output token ceiling is `min(32_768, model_output_limit)` (`GROUP_MAX_OUTPUT_TOKENS`). The effective context ceiling is `min(65_536, model_context_limit)` (`GROUP_MAX_TOTAL_CONTEXT_TOKEN_UPPER_BOUND`). For each ambiguous group the required output budget is calculated by `calculate_group_output_budget` as `max(GROUP_OUTPUT_TOKEN_FLOOR, encoded_bytes + 512)`, where 4,096 is the floor (`GROUP_OUTPUT_TOKEN_FLOOR`) and the +512 accounts for encoding headroom.

`resolve_tag_groups` requires `model_context_limit` and `model_output_limit` as required keyword-only arguments with no defaults. Omitted required keyword arguments raise standard Python `TypeError`. Both limits are required parameters and are independently fingerprinted; neither is inferred from the other. At the CLI level, these limits are configured via `--model-context-limit` and `--model-output-limit`.

**All-group capacity preflight and error types**:
- `resolve_tag_groups` performs a synchronous all-group capacity preflight across all ambiguous groups in the turn before issuing any model request. If any group exceeds the rendered-prompt byte limit, effective output ceiling, or effective total context ceiling, a `GroupResolutionError` is raised immediately before any network or cache mutation occurs.
- Exact error types: `GroupResolutionError` is raised for structural configuration failures, preflight capacity overruns, duplicate group keys, or invalid group construction. Standard Python `TypeError` is raised when required arguments are missing from `resolve_tag_groups`. `StructuralResponseError` is raised when an LLM response violates the top-level schema, emits ungrounded tags, fails candidate partition coverage, or produces an invalid reason string.

### Protected distinctions and distinct-supplied-tag maximum

- **Distinct-supplied-tag maximum**: The model response partition cannot emit more distinct tags than the count of distinct supplied tags (proposed tags plus existing alternatives) provided to that group. Inventing unsupplied tag paths is strictly prohibited.
- **Protected distinctions**: Semantic distinctions such as negation (e.g., `constraint/no_dogs` vs `constraint/allows_dogs`) or numerical and quantity differences are protected and must not be collapsed into a single consolidated tag.

### Cache identity and ambiguous-group retry policy

Each ambiguous group uses `stage="pruning"` and `cache_stage="pruning_group"`. The request label is `pass_4_group_resolution_g{ordinal}_of_{count}`. The ordinal and count are telemetry only and do not invalidate group caches. The group's semantic and cache identity is determined by its `group_key`, which is a 64-character lowercase hex SHA-256 fingerprint of the group's canonical content. The group_key enters the semantic cache key; it is not the request label. The 64-character group fingerprint is excluded from all public renderers and exports.

Each ambiguous group is executed, cached, and retried independently under standard `IngestionStageRunner` policy (supporting up to 3 validation regeneration attempts per ambiguous group on transient structural failures).

### Retirement of legacy whole-turn Pass 4 broad route

The legacy whole-turn broad prompt (`PRUNING_PROMPT`), ontology selector/facades (`select_pruning_ontology`, `filter_ontology_for_pruning`, `format_pruning_prompt`), validator (`validate_pruning_response_generator`), legacy metric keys (`pass4_decisions`), cache routes (`pruning_collision`, `pass_4_collision`), and active fixtures were retired rather than left as a secondary callable route. All Pass 4 consolidation is now performed exclusively through the focused group resolution architecture.

### Metrics and audit

Resolution outcomes accumulate in the following aggregated case metrics (from `TURN_TO_CASE_METRIC_KEYS`): `pass4_resolution_groups`, `pass4_deterministic_groups`, `pass4_model_resolved_groups`, `pass4_reused_existing`, `pass4_created_new`, `pass4_final_tags`, `pass4_merged`, `pass4_proposed_tags`. Per-model quality measures include `reused_existing`, `created_new`, `resolution_groups`, `deterministic_groups`, `model_resolved_groups`, `model_resolution_rate`, `merge_factor`, and the full `outcomes` breakdown. Per-interaction quality measures that are undefined when V2 audit data is unavailable are represented as `null` in JSON output and rendered as `"n/a"` in the human-readable summary.

Each interaction's resolution decisions are persisted in a canonical decision audit sidecar stored under `.ingestion_audit/<sha256_of_interaction_id>.json`, where the filename is the SHA-256 hash of the interaction ID (derived by `decision_audit_path`). Sidecar schema version: `canonical_reuse_audit_v1`. Audit stage keys: `"user_concepts"`, `"assistant_concepts"`, `"mapping"`, `"pruning"`. Stage statuses: `"LIVE"`, `"cache"`, `"skip"`. Resolution outcomes recorded in the sidecar: `reuse_existing`, `retain_proposed`, `capacity_retained_proposed`, `exact_existing`, `exact_proposed`, `isolated_new`.

The sidecar is written to disk atomically before the note storage operation (sidecar-before-storage ordering). This guarantees that a crashed or interrupted run can detect inconsistency on the next attempt without silently losing audit data.

The canonical sidecar filename is derived from the SHA-256 hash of the interaction ID, not from the group key or any free-form name. On resume, `validate_sidecars_for_resume` loads and validates the sidecar at the canonical path for every committed note before any execution begins. A reusable case must be empty, complete, or a fully audited contiguous prefix beginning at interaction 1. Notes after a gap, notes without audits, audits without notes, duplicate or unexpected note prefixes, and invalid audit identities are never resumed selectively. Stop-on-failure runs reject the case before provider execution. Retry-until-complete runs atomically move the entire case directory under model-level `_diagnostics/full_case_resets/` and restart that case from interaction 1; they do not remove and regenerate individual earlier notes beneath later ontology state. `build_resumable_work_plan` independently rejects non-contiguous prefixes as a second safety boundary.

For ingestion resume, an orphan sidecar makes the whole case unsafe under the policy above. Separately, when quality reporting reads a corpus without resuming it, an orphan sidecar produces an observable warning but contributes no audits, outcomes, metrics, or samples to non-strict quality output (`strict=False`). In strict quality evaluation (`strict=True`), encountering an orphan or invalid audit record raises `CanonicalReuseQualityError`.

The tag value `"n/a"` (the `NA` sentinel from `src.methods.tag_graph.canonical`) is a forbidden placeholder tag in the ingestion taxonomy; it appears in `FORBIDDEN_EMPTY_TAGS` alongside `"none"`, `"unknown"`, and the empty string. This is distinct from the quality renderer's use of `"n/a"` to display undefined measures in the human summary when V2 audit data is unavailable.

The candidate content field (`"candidate_content"`) and all other source text are not stored in audit sidecars or quality output. The group fingerprint (`group_key`) is excluded from all public renderers and exports and does not appear in the JSON or Markdown quality report.

---

## 6. Architectural & Design Evolution (Commit `3f5a5c0` to `HEAD`)

Below is the chronological evolution of the TagGraph Ingestion & Evaluation system from commit `3f5a5c0` to `HEAD`:

### Phase 1: Modular TagGraph & Evaluation Decoupling (Jul 17 - Jul 25)
* **Commits**: `8de327d`, `c3e7a3d`, `93ed3be`, `b7d4aa2`, `c08b359`, `069c189`, `ae15cd7`, `e2a2a79`, `c367600`, `89d3120`, `767f811`, `da56d37`, `89be4d6`, `9f82d39`, `9b5d737`
* **Key Architecture Changes**:
  * Decoupled monolithic evaluation scripts into modular evaluation runtimes (`atant_runtime.py`, `longmemeval_runtime.py`, `locomo_runtime.py`).
  * Organized TagGraph ingestion into distinct single-responsibility modules (`concepts.py`, `mapping.py`, `pruning.py`, `stage_runner.py`, `validation.py`).
  * Created benchmark compatibility specifications and manifest contracts (`docs/compatibility_manifest.md`, `docs/evaluation_compatibility.md`).

### Phase 2: Multi-Key API Scaling & Load Balancing (Jul 24 - Jul 25)
* **Commits**: `20e2656`, `e8eeb0c`, `96f34ac`, `d6c861e`
* **Key Architecture Changes**:
  * Added multi-key benchmark ingestion support in LLM client factory (`src/llm/factory.py`, `src/llm/openai.py`).
  * Implemented worker key pool rotation and client load balancing to maximize ingestion throughput and overcome per-key rate limits.

### Phase 3: Deferred Ingestion Retry Queue (Jul 26)
* **Commits**: `538d7bb`, `cf407c8`, `0136807`, `18f0615`, `2ee7f92`, `a517658`, `1b6c573`
* **Key Architecture Changes**:
  * Implemented structured failure classification (`IngestionCaseFailure`).
  * Added opt-in multi-round deferred retry queues, allowing transient API timeouts or rate limits to be retried automatically without forfeiting benchmark progress.

### Phase 4: Production 4-Pass Pipeline Overhaul & Preference Tag Mirroring (Jul 31 - Aug 3)
* **Commits**: `6806641`, `71f524e`, `661567e`, `d421370`, `9603556`, `6fdb284`, `288032b`, `273a06c`
* **Key Architecture Changes**:
  * Overhauled `FourPassIngestionPipeline` with strict candidate batching (8 candidates per Pass 3 batch).
  * Decoupled user preference mapping: Pass 3 now maps preferences to base semantic tags, and Python post-processing programmatically mirrors them as `preference/<base_tag>` tags in `"extra"`.
  * Standardized dual-hashing architecture:
    * **SHA-1** (`CasePromptCache` in `cache.py`): Used for generating deterministic disk cache key paths.
    * **SHA-256** (`Manifest` in `manifest.py`): Used for prompt fingerprinting, regression manifests, and prompt immutability audits.

### Phase 5: Deterministic Facts, Retrieval Modularization & Pipeline Hardening (Aug 4 - Aug 7)
* **Commits**: `56aec66`, `5c12327`, `75e463a`, `7fbb885`, `1a49ca4`, `d1b86f8`
* **Key Architecture Changes**:
  * Integrated deterministic rule-based fact extraction (`structured_facts.py`, `structured_extraction.py`), candidate merging (`candidate_dedup.py`), and preservation auditing (`structured_preservation.py`).
  * Modularized localized TagGraph retrieval (`src/methods/tag_graph/retrieval.py`).
  * Added concept alias extraction (`aliases.py`).
  * Refined prompts across extraction, mapping, and pruning passes to optimize precision and eliminate hallucinated tags.

---

## 7. Summary of Key Files

| Module Path | Role & Responsibility |
| :--- | :--- |
| [`src/methods/tag_graph/ingestion/pipeline.py`](file:///Users/tree/Programming/research/long%20term%20memory/memory_retrieval/src/methods/tag_graph/ingestion/pipeline.py) | Main 4-pass pipeline coordinator (`FourPassIngestionPipeline`) |
| [`src/methods/tag_graph/ingestion/concepts.py`](file:///Users/tree/Programming/research/long%20term%20memory/memory_retrieval/src/methods/tag_graph/ingestion/concepts.py) | User (Pass 1) and Assistant (Pass 2) LLM concept extraction |
| [`src/methods/tag_graph/ingestion/mapping.py`](file:///Users/tree/Programming/research/long%20term%20memory/memory_retrieval/src/methods/tag_graph/ingestion/mapping.py) | Pass 3 candidate mapping to ontology paths (batch size 8) |
| [`src/methods/tag_graph/ingestion/pruning.py`](file:///Users/tree/Programming/research/long%20term%20memory/memory_retrieval/src/methods/tag_graph/ingestion/pruning.py) | Pass 4 tag canonicalization and consolidation (retains legacy module name) |
| [`src/methods/tag_graph/ingestion/tag_grouping.py`](file:///Users/tree/Programming/research/long%20term%20memory/memory_retrieval/src/methods/tag_graph/ingestion/tag_grouping.py) | Builds disjoint similarity groups; defines `TagResolutionGroup` and structural limits |
| [`src/methods/tag_graph/ingestion/group_resolution.py`](file:///Users/tree/Programming/research/long%20term%20memory/memory_retrieval/src/methods/tag_graph/ingestion/group_resolution.py) | `resolve_tag_groups`, response validation, `GroupResolutionResult`, reason/denylist enforcement |
| [`src/methods/tag_graph/ingestion/contracts.py`](file:///Users/tree/Programming/research/long%20term%20memory/memory_retrieval/src/methods/tag_graph/ingestion/contracts.py) | Pipeline version constant (`four_pass_hierarchical_v6`) |
| [`src/methods/tag_graph/ingestion/prompts.py`](file:///Users/tree/Programming/research/long%20term%20memory/memory_retrieval/src/methods/tag_graph/ingestion/prompts.py) | Prompt templates for Passes 1-4 including `GROUP_RESOLUTION_PROMPT` |
| [`src/methods/tag_graph/ingestion/metrics.py`](file:///Users/tree/Programming/research/long%20term%20memory/memory_retrieval/src/methods/tag_graph/ingestion/metrics.py) | `INGESTION_METRIC_KEYS` and `TURN_TO_CASE_METRIC_KEYS` (pass4_* aggregated metrics) |
| [`src/methods/tag_graph/ingestion/decision_audit.py`](file:///Users/tree/Programming/research/long%20term%20memory/memory_retrieval/src/methods/tag_graph/ingestion/decision_audit.py) | Sidecar schema, `decision_audit_path`, `validate_sidecars_for_resume` |
| [`src/methods/tag_graph/ingestion/runtime.py`](file:///Users/tree/Programming/research/long%20term%20memory/memory_retrieval/src/methods/tag_graph/ingestion/runtime.py) | Evaluation run orchestration |
| [`src/methods/tag_graph/ingestion/manifest.py`](file:///Users/tree/Programming/research/long%20term%20memory/memory_retrieval/src/methods/tag_graph/ingestion/manifest.py) | `IngestionManifest`, `extraction_prompt_hashes` |
| [`src/evaluations/ingestion_canonical_reuse_quality.py`](file:///Users/tree/Programming/research/long%20term%20memory/memory_retrieval/src/evaluations/ingestion_canonical_reuse_quality.py) | Canonical reuse quality evaluation (`QUALITY_SCHEMA_VERSION`, `EXPECTED_MEASURE_KEYS`) |
| [`src/evaluations/ingestion_quality.py`](file:///Users/tree/Programming/research/long%20term%20memory/memory_retrieval/src/evaluations/ingestion_quality.py) | Overall ingestion quality CLI entrypoint |
| [`src/methods/tag_graph/ingestion/preference_tags.py`](file:///Users/tree/Programming/research/long%20term%20memory/memory_retrieval/src/methods/tag_graph/ingestion/preference_tags.py) | Deterministic preference tag mirroring (`preference/<base_tag>`) |
| [`src/methods/tag_graph/ingestion/structured_facts.py`](file:///Users/tree/Programming/research/long%20term%20memory/memory_retrieval/src/methods/tag_graph/ingestion/structured_facts.py) | Deterministic rule-based fact extraction |
| [`src/methods/tag_graph/ingestion/candidate_dedup.py`](file:///Users/tree/Programming/research/long%20term%20memory/memory_retrieval/src/methods/tag_graph/ingestion/candidate_dedup.py) | Deterministic candidate merging & provenance tracking |
| [`src/methods/tag_graph/ingestion/aliases.py`](file:///Users/tree/Programming/research/long%20term%20memory/memory_retrieval/src/methods/tag_graph/ingestion/aliases.py) | Turn concept alias derivation |
| [`src/ingestion/deferred_runtime.py`](file:///Users/tree/Programming/research/long%20term%20memory/memory_retrieval/src/ingestion/deferred_runtime.py) | Deferred ingestion retry queue and failure classification |
| [`src/commands/ingest_benchmark.py`](file:///Users/tree/Programming/research/long%20term%20memory/memory_retrieval/src/commands/ingest_benchmark.py) | Benchmark ingestion CLI entrypoint |
