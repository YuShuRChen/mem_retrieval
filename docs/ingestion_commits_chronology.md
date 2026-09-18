# Ingestion Pipeline Commit Evolution (3f5a5c0 -> HEAD)

This document provides a detailed commit-by-commit timeline and architectural evolution report for the TagGraph Ingestion & Evaluation Framework starting from commit `3f5a5c0` through commit `d1b86f8`.

---

## Commit Timeline & Milestone Breakdown

| Commit | Date | Author | Summary | Category |
| :--- | :--- | :--- | :--- | :--- |
| `3f5a5c0` | 2026-07-17 | Yu-Shu Chen | Initial baseline refactoring | Ingestion Baseline |
| `8de327d` | 2026-07-17 | Yu-Shu Chen | 07/17 version updates | Core Ingestion |
| `c3e7a3d` | 2026-07-18 | Yu-Shu Chen | Timeout logic implementation | Error Recovery |
| `93ed3be` | 2026-07-21 | Yu-Shu Chen | 7/21 LongMemEval to TagGraph conversion updates | Benchmark Runtimes |
| `b7d4aa2` | 2026-07-21 | Yu-Shu Chen | 7/21 refactor of pipeline components | Modularization |
| `c08b359` | 2026-07-21 | Yu-Shu Chen | Minor fixes in prompt formatting | Bug Fixes |
| `069c189` | 2026-07-22 | Yu-Shu Chen | 7/22 version updates | Integration |
| `ae15cd7` | 2026-07-22 | Yu-Shu Chen | 7/22 pipeline refactor | Refactoring |
| `e2a2a79` | 2026-07-23 | Yu-Shu Chen | Extraction stage separation | Concept Extraction |
| `c367600` | 2026-07-24 | Yu-Shu Chen | Refactor: organize evaluation framework package | Evaluation Framework |
| `89d3120` | 2026-07-24 | Yu-Shu Chen | Refactor: reduce benchmarking package to shared infrastructure | Evaluation Framework |
| `767f811` | 2026-07-24 | Yu-Shu Chen | Refactor: organize benchmark ingestion and evaluation infrastructure | Evaluation Framework |
| `da56d37` | 2026-07-24 | Yu-Shu Chen | Refactor: consolidate benchmark ingestion runtimes | Evaluation Framework |
| `89be4d6` | 2026-07-24 | Yu-Shu Chen | Refactor: register benchmark ingestion runtimes by specification | Specification Registry |
| `9f82d39` | 2026-07-24 | Yu-Shu Chen | Refactor: formalize evaluation compatibility interfaces | Specifications |
| `9b5d737` | 2026-07-24 | Yu-Shu Chen | Chore: finalize evaluation package cleanup | Cleanup |
| `20e2656` | 2026-07-24 | Yu-Shu Chen | Fixed multi-client initialization errors | Bug Fixes |
| `e8eeb0c` | 2026-07-24 | Yu-Shu Chen | Feat: support multi-key benchmark ingestion | Multi-API Scaling |
| `96f34ac` | 2026-07-25 | Yu-Shu Chen | Multiple API client pool rotation | Multi-API Scaling |
| `538d7bb` | 2026-07-26 | Yu-Shu Chen | Test: define deferred ingestion retry contract | Testing |
| `cf407c8` | 2026-07-26 | Yu-Shu Chen | Feat: add opt-in deferred retry mode | Deferred Queue |
| `0136807` | 2026-07-26 | Yu-Shu Chen | Feat: return structured ingestion case failures | Error Recovery |
| `18f0615` | 2026-07-26 | Yu-Shu Chen | Feat: retry failed ingestion cases in deferred rounds | Deferred Queue |
| `2ee7f92` | 2026-07-26 | Yu-Shu Chen | Feat: classify deferred and terminal ingestion failures | Error Recovery |
| `a517658` | 2026-07-26 | Yu-Shu Chen | Feat: configure and report deferred ingestion retries | Reporting |
| `1b6c573` | 2026-07-26 | Yu-Shu Chen | Docs: document deferred ingestion retry behavior | Documentation |
| `6806641` | 2026-07-31 | Yu-Shu Chen | 7/30 version updates and refactor handoff | Refactoring |
| `71f524e` | 2026-08-01 | Yu-Shu Chen | 8/1 minor improvements | Minor Enhancements |
| `661567e` | 2026-08-01 | Yu-Shu Chen | Correct progress bar & output formatting | Terminal UI |
| `d421370` | 2026-08-01 | Yu-Shu Chen | New four-pass pipeline overhaul | Ingestion Architecture |
| `9603556` | 2026-08-02 | Yu-Shu Chen | Preference tag mapping decoupling & mirroring | Preference Ingestion |
| `6fdb284` | 2026-08-03 | Yu-Shu Chen | Map Pass 3 candidate batching updates | Concept Mapping |
| `288032b` | 2026-08-03 | Yu-Shu Chen | SHA-256 prompt hashing & prompt manifests | Cache & Regression |
| `273a06c` | 2026-08-03 | Yu-Shu Chen | Deferred queue processing refactor | Deferred Queue |
| `d6c861e` | 2026-08-03 | Yu-Shu Chen | API client handler split | LLM Infrastructure |
| `56aec66` | 2026-08-04 | Yu-Shu Chen | Test: characterize existing retrieval configurations | Retrieval Testing |
| `5c12327` | 2026-08-04 | Yu-Shu Chen | Refactor: modularize localized TagGraph retrieval | Retrieval |
| `75e463a` | 2026-08-05 | Yu-Shu Chen | Deploy setup & configuration | Deployment |
| `7fbb885` | 2026-08-06 | Yu-Shu Chen | Prompts tuning and schema updates | Prompts |
| `1a49ca4` | 2026-08-06 | Yu-Shu Chen | Concept alias extraction and injection | Concept Aliases |
| `d1b86f8` | 2026-08-07 | Yu-Shu Chen | Ingestion pipeline fixes & terminal output cleanup | Ingestion Hardening |

---

## Major Design Milestones & Key Architectural Shifts

### 1. Evaluation & Benchmarking Modularization (July 24, 2026)
* Prior to these commits, evaluation logic was mixed within benchmark translation scripts.
* Commits `c367600` through `9b5d737` established `src/evaluations/ingestion/` as a dedicated framework package.
* Runtimes were standardized under specification interfaces (`atant_runtime.py`, `longmemeval_runtime.py`, `locomo_runtime.py`) and documented in `docs/evaluation_compatibility.md` and `docs/ingestion_runtime_matrix.md`.

### 2. Multi-Key Parallel Benchmark Execution (July 24-25, 2026)
* Commits `e8eeb0c` and `96f34ac` introduced multi-key support in `src/llm/factory.py` and `src/llm/openai.py`.
* Enables benchmark runners to distribute turns across an array of API keys in round-robin fashion, overcoming single-account rate limits.

### 3. Opt-In Deferred Ingestion Retry System (July 26, 2026)
* Commits `538d7bb` through `1b6c573` added the deferred retry queue mechanism.
* Ingestion errors are classified into `IngestionCaseFailure`. Transient issues (HTTP 429, timeouts) are postponed to deferred queue passes while hard errors terminate immediately.
* Documented in `docs/ingestion_process_summary.md`.

### 4. Production Four-Pass Pipeline & Preference Mirroring Overhaul (August 1-3, 2026)
* Commit `d421370` launched the production `FourPassIngestionPipeline` structure.
* Commit `9603556` decoupled preference extraction from tag names. Pass 3 maps preferences to standard semantic base tags, and post-processing mirrors them as `preference/<base_tag>` under `"extra"`.
* Commit `6fdb284` introduced Pass 3 candidate batching (`MAPPING_BATCH_SIZE = 8`).
* Commit `288032b` added SHA-256 prompt hashing to ensure prompt regression protection.

### 5. Deterministic Fact Extraction, Retrieval Modularization & Aliases (August 4-7, 2026)
* Commits `56aec66` and `5c12327` modularized retrieval logic in `src/methods/tag_graph/retrieval.py`.
* Commit `1a49ca4` added concept alias generation (`aliases.py`).
* Commit `d1b86f8` finalized pipeline error handling, progress reporting, and state validation.
