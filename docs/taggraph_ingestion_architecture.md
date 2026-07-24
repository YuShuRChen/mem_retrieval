# TagGraph Ingestion Architecture

This document describes the structure, module ownership, and data flow of the modularized four-pass TagGraph Ingestion system.

## Ingestion Flow (Four-Pass Pipeline)

Each user-assistant interaction is processed through a sequential sequence of stages:

1. **Pass 1: User Concept Extraction**
   - Identifies candidate concepts mentioned in the current user turn.
   - Restricts references using previous conversation history.

2. **Pass 2: Assistant Concept Extraction**
   - Identifies candidate concepts mentioned in the current assistant turn.
   - Skipped if the assistant turn content is empty.

3. **Combine Candidate Concepts**
   - Combines user turn concepts first, then assistant turn concepts sequentially.
   - If no candidates are found, Passes 3 and 4 are skipped entirely.

4. **Pass 3: Concept Mapping**
   - Maps every candidate concept to a category and hierarchical ontology tag.
   - Restricts tags to reuse/improve on the existing ontology.
   - Enriches mappings with candidate details.

5. **Pass 4: Pruning and Canonicalization**
   - Canonicalizes categories and tags.
   - Filters out redundant or synonyms from the final tag set.

6. **Deterministic Post-Validation**
   - Cleans up tags, normalizes categories, and filters out prohibited or malformed paths.

```
                  Turn Dialog Input
                         │
                         ▼
        ┌──────────────────────────────────┐
        │ 1. User Concept Extraction       │
        └────────────────┬─────────────────┘
                         │
                         ▼
        ┌──────────────────────────────────┐
        │ 2. Assistant Concept Extraction  │
        └────────────────┬─────────────────┘
                         │
                         ▼
             Combine Candidate Concepts
                         │
                  Is empty? ───► YES ───► Skip Mapping & Pruning
                         │
                         ▼ NO
        ┌──────────────────────────────────┐
        │ 3. Exact Concept Mapping         │
        └────────────────┬─────────────────┘
                         │
                         ▼
        ┌──────────────────────────────────┐
        │ 4. Pruning and Canonicalization  │
        └────────────────┬─────────────────┘
                         │
                         ▼
             Deterministic Post-Validation
                         │
                         ▼
                Categorized Tag Set
```

## Dependency Direction

To ensure strict decoupling, dependencies flow in one direction only:

```
evaluations (benchmark orchestration, cache, artifacts)
       │
       ▼
methods/tag_graph/ingestion (generic validation, concepts, mapping, pruning, prompts)
       │
       ▼
llm (generic parsing, transport, provider retries, errors)
```

Ingestion modules (`src.methods.tag_graph.ingestion`) must not import anything from `src.evaluations` or database storage layers (`TagGraph`).

## Module Responsibilities

### LLM Layer (`src/llm/`)
* **`errors.py`**: Classifies generic LLM errors (retries, rate limits, transport failures).
* **`parsing.py`**: Extracts valid JSON objects from response strings. Completely independent of the `tag_graph` patterns.
* **`retry.py`**: Executes provider-level backoff and transient retry loops. Owns all provider retry logic exclusively (provider-client decorators are removed). Injectable sleeping is supported.

### Ingestion Layer (`src/methods/tag_graph/ingestion/`)
* **`prompts.py`**: Owns exact byte-for-byte prompt templates and formatters.
* **`validation.py`**: Verifies structure, constraints, mapping keys, and candidate groundings.
* **`circuit_breaker.py`**: Tracks consecutive structural errors and trips if failure limit (8) is reached.
* **`stage_runner.py`**: Coordinates cache lookup, live run, response parsing, and validation-driven regeneration.
* **`concepts.py`**: Executes Pass 1 and Pass 2.
* **`mapping.py`**: Executes Pass 3 mapping and candidate enrichment.
* **`pruning.py`**: Executes Pass 4 canonicalization and redundancy cleanup.
* **`pipeline.py`**: Orchestrates single-turn ingestion execution.

### Evaluations Layer (`src/evaluations/`)
* **`evaluations/ingestion/cache.py`**: Manages case-specific disk lookup for caching prompt responses.
* **`evaluations/ingestion/artifacts.py`**: Records raw LLM output on validation failures.
* **`evaluations/ingestion/pipeline_factory.py`**: Connects evaluation-owned resources with the ingestion pipeline.
* **`longmemeval_to_taggraph.py`**: Orchestrates parallel worker threads, dataset traversal, and writes notes to TagGraph.

## Policy Boundaries
* **Caching Policies**: Supports `CasePromptCache` (normal read/write), `NullCache` (true no-cache: neither read nor write), and `RefreshCache` (force refresh: ignores existing cache, but writes new successful responses to disk). Cache keys remain SHA-1 hashes of the prompt bytes.
* **Structural Circuit Breaker**: Tracks consecutive structural errors (missing keys, invalid JSON) and raises a fatal event across workers.
* **Validation Regeneration**: Retries stage-level execution up to 3 times on semantic validation failures.
* **Candidate-Free Ingests**: If no candidates are extracted, it fallbacks to `system/no_memory_worthy_content` rather than aborting.
* **Metric semantics**: The pruning validator counts both `proposed` and `retained` metrics matching legacy counts.

## Known Deferred Issues
* **Pass 4 Metrics**: `proposed` and `retained` both count final pruned tags. This is preserved for backward-compatibility.
* **iMessage notifications**: Alerts are best-effort and failures are caught silently.
