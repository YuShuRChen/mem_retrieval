# TagGraph Ingestion Architecture

This document describes the structure, module ownership, authority boundaries, and data flow of TagGraph's four-stage ingestion implementation. The four stages are user extraction, assistant extraction, hierarchical mapping, and canonicalization. Validation, structured-fact gating, recovery, and post-processing support those stages; they are not extra semantic passes or a fixed API-call count.

For the ARR October revision, distinguish this implementation description from the archived corpus. The frozen QA reference uses corpus `03e2b694` and is pinned on branch `codex/taggraph-frozen-qa`; its profile is `reproducibility/taggraph_frozen_qa/profile.json` on that branch. The retrieval source reference includes later ingestion repair code (v10), while inspected archived corpus manifests record repair v8 and continuation from earlier policies. Do not infer that every archived note exercised the latest recovery path. See [the frozen reference guide](../reproducibility/taggraph_frozen_qa/README.md).

The stored notes/ontology, reconstructed graph, and frozen matching index have distinct roles. See [structured-index construction](taggraph_structured_index.md) for topic identifiers, Extra edges, and direct note memberships. In particular, the frozen evaluation does not obtain its candidates by calling the general graph-search API.

## Ingestion Flow (Four-Pass Pipeline & Python Infrastructure)

Each user-assistant dialogue turn is processed through the following sequence:

1. **Pass 1 & Pass 2: LLM Concept Extraction**
   - Identifies retrieval-relevant memory concepts explicitly stated in the current user turn (Pass 1) and assistant turn (Pass 2).
   - Assigns semantic 5W category (`who`, `what`, `when`, `where`, `why`, `extra`), semantic concept type, and one contiguous supporting source span.
   - Uses previous dialogue context strictly to resolve coreferences/pronouns.

2. **Python Validation & Recovery**
   - Resolves evidence to an actual contiguous span in the designated source, allowing specified display/token normalization; the raw model quote need not be a byte-identical substring.
   - Applies policy-versioned recovery where independently grounded. Later repair extensions must not be retroactively attributed to frozen notes.
   - Executes narrow LLM repair for missing or invalid semantic fields (`type`/`category`) or malformed evidence.

3. **Deterministic Structured Backstop**
   - Scans turn text for explicit numbers, dates, durations, frequencies, or currencies.
   - Admits facts **only** if strictly contained inside LLM-selected candidate evidence.
   - Assigns fixed schema classifications in Python:
     * `MONEY`, `PERCENTAGE`, `COUNT`, `MEASUREMENT`, `DIMENSIONS` → `fact/what`
     * `DATE`, `TIME`, `TIME_RANGE`, `DURATION`, `FREQUENCY` → `temporal/when`

4. **Candidate Merge & Early Exit**
   - Merges LLM concepts with eligible deterministic structured candidates, building provenance maps.
   - If candidate set is empty, returns empty 5W+Extra tag lists with `has_memory_worthy_content = False` (skipping Passes 3 & 4).

5. **Pass 3: Concept Mapping (Sole Ontology Mapping Authority)**
   - Maps each candidate concept to an ordinary semantic path with 2–6 components (processed in batches of up to 8 candidates). Ontology ancestors and preference mirrors are separate structures and do not share a universal 2–6 depth bound.
   - Does **not** assign 5W categories; categories and types are strictly inherited from Pass 1/2 or the fixed structured schema.

6. **Python Tag Integrity & Validation**
   - Verifies exact candidate coverage and tag-format syntax.
   - Normalizes reserved `preference/` tag prefixes while preserving candidate type integrity.

7. **Pass 4: Canonicalization and Consolidation (Sole Synonym Authority)**
   - Serves as the sole authority for semantic equivalence judgment and canonical tag grouping.
   - **Consolidation policy**: Every supplied candidate ID must survive exactly once (no candidates are removed).
   - Code modules and functions retain legacy names (`pruning.py`, `prune_mappings()`) for backward compatibility.

8. **Python Post-Processing & Diagnostics**
   - Enforces exact candidate partition validation.
   - Performs mechanical preference tag mirroring: candidates with `type == "preference"` automatically generate mirrored retrieval tags `preference/<base_tag>` under `"extra"`.
   - Derives conservative surface-form aliases from candidate evidence/content (without inventing semantic synonyms).
   - Runs provenance, preservation audit, and diagnostics tracking.

```text
  LLM Pass 1/2
    semantic memory selection
    semantic type + 5W category for LLM concepts
    one contiguous supporting source span
          ↓
  Python validation/recovery
    schema + exact-grounding enforcement
    harmless normalization
    exact-source reconstruction when independently grounded
    targeted LLM repair for unresolved fields
          ↓
  Deterministic structured backstop
    only inside LLM-selected evidence
    explicit/lossless structured values only
    fixed schema classification:
        fact/what or temporal/when
          ↓
  LLM Pass 3
    sole ontology-tag mapping authority
          ↓
  Python
    exact candidate coverage
    tag-format validation
    inherited category/type integrity
          ↓
  LLM Pass 4
    semantic equivalence + canonicalization
    every candidate survives exactly once
          ↓
  Python
    exact partition validation
    mechanical preference mirroring
    conservative aliases from candidate evidence/content
    provenance + preservation diagnostics
```

## Dependency Direction

The run entry point composes shared orchestration with method-owned processing:

```
commands / benchmark ingestion profiles
       │
       ▼
ingestion (shared concurrency, retries, contracts, progress)
       │
       ▼
methods/tag_graph/ingestion (concepts, mapping, canonicalization, formatting, store)
       ├── semantic stages → llm (transport/parsing/retries)
       └── store adapter → TagGraph (notes and ontology persistence)
```

The semantic pipeline does not depend on evaluation metrics. Shared run orchestration lives under `src.ingestion`; the method-owned `store.py` legitimately imports `TagGraph` to persist notes and ontology state. That storage adapter is distinct from concept extraction and validation, so a blanket prohibition on all ingestion-module imports of `TagGraph` would misdescribe the implementation.

## Module Responsibilities

### LLM Layer (`src/llm/`)
* **`errors.py`**: Classifies generic LLM errors (retries, rate limits, transport failures).
* **`parsing.py`**: Extracts valid JSON objects from response strings. Completely independent of `tag_graph` patterns.
* **`retry.py`**: Executes provider-level backoff and transient retry loops. Owns all provider retry logic exclusively.

### Ingestion Layer (`src/methods/tag_graph/ingestion/`)
* **`prompts.py`**: Owns exact prompt templates and formatters.
* **`concepts.py`**: Executes Pass 1 and Pass 2 LLM extraction.
* **`extraction.py` & `structured_extraction.py`**: Grounded extraction handlers and deterministic structured value extraction.
* **`structured_fact_gating.py`**: Admits structured facts only inside LLM-selected evidence spans.
* **`structured_candidates.py`**: Converts eligible structured facts into candidates with fixed `fact/what` or `temporal/when` schema assignments.
* **`mapping.py`**: Executes Pass 3 tag mapping in candidate batches.
* **`pruning.py`**: Executes Pass 4 canonicalization and consolidation (retaining legacy module name for compatibility).
* **`preference_tags.py`**: Mirrors `preference/<base_tag>` tags into `"extra"` for preference candidates.
* **`aliases.py`**: Derives surface-form concept aliases from grounded evidence/content.
* **`validation.py`**: Verifies exact candidate coverage, partition completeness, tag syntax, and grounding.
* **`circuit_breaker.py`**: Tracks consecutive structural errors and trips if failure limit (8) is reached.
* **`stage_runner.py`**: Coordinates cache lookup, live run, response parsing, and validation-driven regeneration.
* **`pipeline.py`**: Orchestrates single-turn ingestion execution.

### TagGraph Ingestion Framework (`src/methods/tag_graph/ingestion/`)
* **`cache.py`**: Manages case-specific disk lookup for caching prompt responses (`CasePromptCache`).
* **`artifacts.py`**: Records raw LLM output on validation failures.
* **`pipeline_factory.py`**: Connects case-level resources with the ingestion pipeline.
* **`runtime.py`**: Executes four-pass ingestion for one canonical case (`FourPassCaseRunner`).
* **`method.py`**: Implements `FourPassIngestionMethod`, orchestrating run preflight, manifests, and metrics.

## Policy Boundaries
* **Authority Ownership**:
  * **Pass 1/2**: Owns semantic memory selection, 5W category, and semantic type for LLM concepts.
  * **Deterministic Backstop**: Owns fixed schema classification for explicit typed facts contained within LLM evidence.
  * **Pass 3**: Owns semantic ontology-tag mapping.
* **Caching & Hashing Policies**: Supports `CasePromptCache` (normal read/write), `NullCache` (true no-cache), and `RefreshCache` (force refresh, writing new successful responses). Prompt hashing follows a dual-hashing design:
  * **SHA-1** (`cache.py`): Used for generating deterministic `CasePromptCache` file path keys.
  * **SHA-256** (`manifest.py`): Used for prompt fingerprinting, regression manifests, and prompt immutability audits.
* **Structural Circuit Breaker**: Tracks consecutive structural errors (missing keys, invalid JSON) and raises a fatal event across workers.
* **Validation Regeneration**: Retries stage-level execution up to 3 times on semantic or structural validation failures.
* **Candidate-Free Ingests**: If no candidates are extracted by Pass 1/2 (or gated structured backstop), the pipeline returns empty 5W+Extra tag lists with `has_memory_worthy_content = False` (skipping Passes 3 & 4).

## Pass 4 Group Resolution

Pass 4 includes a focused group-resolution sub-stage implemented in `group_resolution.py`, activated when similarity groups require a model decision. The pipeline version is `four_pass_hierarchical_v6`.

**Grouping policy**: Similarity groups are built using `compare_canonical_tag_pair` as the scorer. A proposed-to-proposed or existing-to-proposed edge requires a score at or above the threshold of 6,000. Each existing-tag edge requires a matched proposed tag at that threshold; an existing tag cannot join a group through connectivity alone. Candidate content is model evidence, not graph connectivity: high similarity is a signal for the model to evaluate, not authorization to merge automatically. Similarity evidence is discovery-only and cannot itself authorize an automatic merge.

**Cache and request identity**: Each ambiguous group runs under `stage="pruning"`, `cache_stage="pruning_group"`, with request label `pass_4_group_resolution_g{ordinal}_of_{count}`. The ordinal and count are telemetry only and do not invalidate group caches. The `group_key` is a 64-character lowercase hex SHA-256 fingerprint that enters the semantic cache key; it is not the request label. The 64-character group fingerprint is excluded from all public renderers and exports. Each ambiguous group is retried and cached independently under standard stage runner policy.

**Capacity and preflight**: Structural bounds (64/32/32) are enforced during group construction (`build_tag_resolution_groups`). Output ceiling is `min(32_768, model_output_limit)`; context ceiling is `min(65_536, model_context_limit)`. Both `model_output_limit` and `model_context_limit` are required keyword-only arguments and are independently fingerprinted. Required CLI flags: `--model-output-limit` and `--model-context-limit`. `resolve_tag_groups` performs a synchronous all-group capacity preflight check across all ambiguous groups in the turn, raising `GroupResolutionError` immediately if any group exceeds prompt byte limits or token ceilings before issuing any model request. `StructuralResponseError` is raised on response schema or partition violations, and missing required keyword arguments raise standard `TypeError`.

**Protected distinctions**: Semantic distinctions such as negation and numeric qualifiers are protected from being collapsed. The response partition cannot emit more distinct tags than supplied to the group.

**Retirement of legacy broad route**: The old broad prompt (`PRUNING_PROMPT`), ontology selectors/facades, validator, legacy metric keys (`pass4_decisions`), and collision cache routes were retired rather than left as a callable route.

See `docs/ingestion_process_summary.md` §5 for the complete group-resolution specification including schemas, reason contracts, metrics, and audit rules.
