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
1. **Single Contiguous Grounding Verification**: `match_evidence()` in [`src/methods/tag_graph/ingestion/evidence.py`](file:///Users/tree/Programming/research/long%20term%20memory/memory_retrieval/src/methods/tag_graph/ingestion/evidence.py) (`evidence_match_v3`) validates that `evidence` corresponds to exactly one contiguous span in the designated source text. Ellipsis wildcard stitching across distant source fragments is prohibited (`EvidenceStatus.NONCONTIGUOUS`), triggering targeted evidence-only LLM repair.
2. **ID Assignment**: Alphanumeric IDs prefixed with `"u"` (e.g. `u1`, `u2`) or `"a"` (e.g. `a1`, `a2`) are programmatically assigned.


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
| **Post-Processing** | `pipeline.py` | Retained mappings + candidate metadata | `TurnIngestionResult` | Mirror `preference/...` tags; derive turn aliases; run preservation audit |

---

## 4. Deferred Ingestion Retry System & Error Handling

The evaluation framework incorporates an opt-in **Deferred Ingestion Retry System** ([`src/evaluations/ingestion/deferred_runtime.py`](file:///Users/tree/Programming/research/long%20term%20memory/memory_retrieval/src/evaluations/ingestion/deferred_runtime.py)) to ensure robust execution during large-scale benchmark ingestion.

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
* **Terminal Progress Reporting**: Live progress output with failure diagnostics, retry round summaries, and pass rate metrics (`src/evaluations/ingestion/terminal_output.py`).

---

## 5. Architectural & Design Evolution (Commit `3f5a5c0` to `HEAD`)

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

## 6. Summary of Key Files

| Module Path | Role & Responsibility |
| :--- | :--- |
| [`src/methods/tag_graph/ingestion/pipeline.py`](file:///Users/tree/Programming/research/long%20term%20memory/memory_retrieval/src/methods/tag_graph/ingestion/pipeline.py) | Main 4-pass pipeline coordinator (`FourPassIngestionPipeline`) |
| [`src/methods/tag_graph/ingestion/concepts.py`](file:///Users/tree/Programming/research/long%20term%20memory/memory_retrieval/src/methods/tag_graph/ingestion/concepts.py) | User (Pass 1) and Assistant (Pass 2) LLM concept extraction |
| [`src/methods/tag_graph/ingestion/mapping.py`](file:///Users/tree/Programming/research/long%20term%20memory/memory_retrieval/src/methods/tag_graph/ingestion/mapping.py) | Pass 3 candidate mapping to ontology paths (batch size 8) |
| [`src/methods/tag_graph/ingestion/pruning.py`](file:///Users/tree/Programming/research/long%20term%20memory/memory_retrieval/src/methods/tag_graph/ingestion/pruning.py) | Pass 4 tag canonicalization and consolidation (retains legacy module name) |
| [`src/methods/tag_graph/ingestion/preference_tags.py`](file:///Users/tree/Programming/research/long%20term%20memory/memory_retrieval/src/methods/tag_graph/ingestion/preference_tags.py) | Deterministic preference tag mirroring (`preference/<base_tag>`) |
| [`src/methods/tag_graph/ingestion/structured_facts.py`](file:///Users/tree/Programming/research/long%20term%20memory/memory_retrieval/src/methods/tag_graph/ingestion/structured_facts.py) | Deterministic rule-based fact extraction |
| [`src/methods/tag_graph/ingestion/candidate_dedup.py`](file:///Users/tree/Programming/research/long%20term%20memory/memory_retrieval/src/methods/tag_graph/ingestion/candidate_dedup.py) | Deterministic candidate merging & provenance tracking |
| [`src/methods/tag_graph/ingestion/aliases.py`](file:///Users/tree/Programming/research/long%20term%20memory/memory_retrieval/src/methods/tag_graph/ingestion/aliases.py) | Turn concept alias derivation |
| [`src/methods/tag_graph/ingestion/prompts.py`](file:///Users/tree/Programming/research/long%20term%20memory/memory_retrieval/src/methods/tag_graph/ingestion/prompts.py) | Prompt templates for Passes 1-4 |
| [`src/evaluations/ingestion/deferred_runtime.py`](file:///Users/tree/Programming/research/long%20term%20memory/memory_retrieval/src/evaluations/ingestion/deferred_runtime.py) | Deferred ingestion retry queue and failure classification |
| [`src/evaluations/ingest_benchmark.py`](file:///Users/tree/Programming/research/long%20term%20memory/memory_retrieval/src/evaluations/ingest_benchmark.py) | Benchmark ingestion CLI entrypoint |
