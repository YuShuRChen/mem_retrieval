# Refactor handoff

This document is a snapshot of the repository on 2026-07-27. It is intended
for a later refactor performed with a lower-reasoning model. Read this before
changing package layout, public interfaces, note formats, ingestion prompts,
retry behavior, or evaluation semantics.

The most important rule is: treat the tests and the generated-corpus formats
as contracts. The code has already gone through a large package-ownership
refactor, and many apparently redundant compatibility seams are deliberate.

## 1. Current baseline

- Branch: `main`, at commit `1b6c573`.
- Test command: `pytest -q`
- Baseline result: **700 passed in 34.47 seconds**.
- `pytest.ini` adds the repository root to pytest's import path, so a fresh
  checkout can run tests before installation.
- The working tree already has user-owned modifications to `src.zip` and
  `tests.zip`. Do not overwrite or regenerate those archives without asking.
- `benchmark/`, `data/`, `notebooks/`, `references/`, `config.json`, and logs
  exist locally but are ignored by Git. They are still relevant research
  material, but they are not the maintained tracked source of truth.

Useful validation commands:

```bash
python -m pip install -e ".[dev]"
pytest -q
memory-ingest --help
memory-evaluate --help
```

`pyproject.toml` defines an editable/installable project while preserving the
existing `src.*` package name. Prefer installed console commands or
`python -m ...`; direct execution such as `python src/main.py` is unsupported.

## 2. What this repository is

The maintained project is primarily a Python research framework for:

1. normalizing long-term-memory benchmarks into shared cases, interactions,
   and queries;
2. ingesting interactions into a file-backed 5W ontology/knowledge graph;
3. retrieving notes with either a local ontology walk or an adaptive random
   walk;
4. evaluating retrieval and optional generated answers;
5. preserving older experiment entry points long enough to reproduce paper
   results.

There are also two incompletely integrated alternative systems:

- a vendored TypeScript slice of OpenClaw memory search;
- a vendored A-MEM Python project.

Neither alternative is currently a working backend through `src/main.py`.

The effective high-level flow is:

```text
raw benchmark file
    -> benchmark adapter
    -> BenchmarkCase / BenchmarkInteraction / BenchmarkQuery
    -> four-pass LLM ingestion
    -> one case directory containing ontology.md + note Markdown + manifest/cache/logs
    -> retrieval adapter (TagGraph or AdaptiveGraph)
    -> benchmark-specific relevance decision
    -> retrieval metrics and optional answer metrics
    -> CSV + optional detailed JSON + provenance sidecar
```

## 3. Repository map and source-of-truth status

### Tracked, maintained areas

- `src/`: application code, evaluation framework, memory methods, and vendored
  alternative implementations.
- `tests/`: the active 700-test Python suite and fixtures.
- `tools/`: maintained dataset conversion utilities.
- `docs/`: architecture and compatibility documentation.
- `artifacts/evaluation_results/raw/`: 96 tracked raw research result CSVs.
- `artifacts/evaluation_results/summaries/`: 2 tracked curated summary CSVs.
- `README.md`: currently only contains the title `mem_retrieval`; it is not a
  useful project guide.
- `MIGRATION.md`: an old, mostly unrealized OpenClaw integration plan. It
  describes external directories and APIs that do not match the present code.
- `pyproject.toml`: install metadata, maintained dependencies, package
  discovery, and console entry points.
- `src/requirements.txt`: older flat dependency list retained for
  compatibility; it is unpinned and incomplete for A-MEM.
- `pytest.ini`: limits discovery to `tests/` and makes the repository root
  importable during tests.
- `src.zip`, `tests.zip`: tracked snapshots, not source of truth. They contain
  duplicate code, caches, and `__MACOSX` entries.
- `test.csv`, `eval_out_test.csv` and their metadata sidecars: small tracked
  sample evaluation outputs.
- `manage_data.py`: a one-off Hugging Face uploader that executes immediately
  on import and uploads `references/data/`. Treat it as an operational script,
  not a library module.

### Ignored but locally present areas

- `benchmark/`: about 2.8 GiB. Contains the ATANT and LongMemEval datasets and
  a nested checkout of LoCoMo (including its own `.git` directory).
- `data/`: about 52 MiB and over 26,000 files. Contains extracted corpora and
  small golden corpora.
- `notebooks/`: historical experiment/debug scripts and paper notes. Despite
  the name, these are mostly `.py` and `.md`, not notebooks.
- `references/`: old application/evaluation implementations and a large set
  of extracted ontology files.
- `config.json`: local backend selection; currently selects `tag_graph` and
  `data/notes`.
- `.idea/`, logs, `test-q1/`, caches, and `alert.sh`: local development state.

Do not silently move ignored research data into tracked source or delete it as
“unused.” It is outside the active package, but may be needed for reproducing
results.

## 4. Architectural boundaries that tests enforce

The architecture tests are deliberate guardrails:

- `src/evaluations/benchmarking/` owns shared contracts, adapter protocols,
  registries, capabilities, profiles, note identity, and run-summary shapes.
  It must not own ingestion/evaluation workflow orchestration or import
  method-specific implementations.
- `src/evaluations/benchmarks/` owns dataset parsing and benchmark-specific
  relevance semantics. Adapters must not import workflow runners.
- `src/evaluations/ingestion/` owns ingestion orchestration, artifacts,
  caches, manifests, retries, concurrency, rendering, and runtime
  registration.
- `src/evaluations/evaluation/` owns retrieval/answer evaluation, note-source
  indexing, provenance, metrics, and result serialization.
- `src/methods/tag_graph/ingestion/` owns the semantics of extracting one
  interaction through four LLM passes. It must not know about benchmark
  adapters or evaluation runners.
- `src/llm/` must not depend on evaluations or TagGraph.
- Method packages must not depend on evaluation workflow packages.
- Compatibility code is isolated under
  `src/evaluations/compatibility/` or thin root-level wrapper CLIs.

The root of `src/evaluations/` is allowlisted. Adding arbitrary modules there
will fail architecture tests; place shared workflow code in `ingestion/` or
`evaluation/`, dataset code in `benchmarks/`, and neutral contracts in
`benchmarking/`.

## 5. Shared method interface and backend entry point

### `src/methods/base.py`

`Base` is an abstract file-backed memory interface:

- constructor ensures `storage_dir` exists and stores `llm`;
- `_load_storage(pattern)` recursively reads matching files and returns
  relative paths plus text;
- `_write_note(path, content)` prevents path traversal outside
  `storage_dir`;
- `remember(fields)` accepts a method-specific field dictionary;
- `query(text)` is documented to return LLM-ready chat messages.

The interface is narrower in theory than in practice:

- TagGraph follows the `remember(dict)` / `query() -> chat messages` shape.
- Evaluation bypasses `Base.query()` and uses method-specific raw retrieval
  adapters so it can access filenames and scores.
- OpenClaw implements the class but both methods raise `NotImplementedError`.
- A-MEM has no `Base` adapter.

If this interface is refactored, first decide whether the desired public
contract is “memory returns an answer prompt” or “memory returns ranked
retrieval hits.” The repository currently supports both through separate
paths, which is a major source of ambiguity.

### `src/main.py`

`get_backend(config_path=None)` reads JSON with:

```json
{"backend": "tag_graph", "storage_dir": "data/notes"}
```

Relative storage paths resolve against the repository root.

- `tag_graph` returns `TagGraph(..., llm=None)`.
- `openclaw` returns the nonfunctional Python stub.
- `a_mem_sys` raises an explanatory `NotImplementedError`.
- unknown names raise `ValueError`.

This is only a backend constructor; it is not the FastAPI service suggested
by the requirements or some old reference files.

## 6. TagGraph storage contract

### Files on disk

Each case/storage directory contains:

- `ontology.md`: an indented bullet hierarchy of canonical tags;
- note files named `YYYY-MM-DD-NNN-<tag-derived-slug>-<6-char-md5>.md`;
- during benchmark ingestion, `ingestion_manifest.json`,
  `ingestion.log`, prompt-cache JSON files, and failed-response text files.

A note has exactly this conceptual format:

```text
#who:person/alice #what:activity/hiking #when:time/weekend #where:place/park #why:n/a #some/extra

### User
...

---

### Assistant
...
```

The first line is parsed for tags. The remaining body is indexed as content.
All five W categories must exist when a stored note is parsed. Missing W
categories are filled with `n/a` at write time. Extra tags have no category
prefix.

### `src/methods/tag_graph/models.py`

- `FiveWs`: frozen lists for `who`, `what`, `when`, `where`, `why`;
  `to_key()` creates the topic grouping identity.
- `Note`: parsed file metadata, content, categorized tags, 5Ws, extras.
- `RetrievalHit`: path, numeric score, content, arbitrary metadata.
- `NA = "n/a"` is the canonical missing value.

### `canonical.py`

- Allowed categories are the five Ws.
- `normalize_tag()` lowercases, turns spaces into underscores, cleans each
  slash-delimited segment, and maps empty-like values to `n/a`.
- `parse_tag()` accepts `#category:value` or uncategorized `#value`.
- `format_tag()` performs the reverse note-line formatting.
- `get_topic_id()` creates a deterministic topic ID from non-`n/a` 5W values.

Changing normalization changes ontology identity, filenames, topic IDs,
cache behavior, and retrieval. Treat it as a data migration.

### `notes.py`

- `parse_note()` requires a date-prefixed filename, a nonempty tag line, all
  five W categories, and a nonempty body.
- `to_filename()` creates deterministic, length-limited filenames. The hash
  is based on the topic ID, while the date and ordinal are supplied
  separately.
- `to_note()` writes tag line + blank line + body.

Note identity is also used to map retrieved notes back to benchmark source
units. Filename changes are therefore evaluation changes, not cosmetic
changes.

### `ontology.py`

- Parses indentation-based bullet Markdown into a `networkx.DiGraph`.
- Canonical hierarchy edges are parent -> child.
- Alias syntax is supported by `@alias`; alias edges are alias -> canonical
  parent with relation `alias-of`.
- `to_markdown()` serializes roots and descendants deterministically.

### `graph.py`

`TagGraph` owns storage lifecycle:

- starts with a dirty in-memory `GraphEngine`;
- `_refresh_engine()` loads all Markdown, creates an empty ontology if the
  directory is empty, parses notes, and rebuilds the graph;
- `remember()` expects precomputed extraction JSON in `fields["response"]`,
  not an LLM client call. It resolves/adds tags, writes ontology changes, and
  writes a note;
- `query()` refreshes if dirty, searches with hard-coded `k=5`, then wraps
  hits as system/user chat messages.

Important lifecycle subtlety: a direct caller that opens an existing
directory and calls `remember()` before any refresh has an empty in-memory
ontology. `FileTagGraphStore` avoids this by refreshing when `ontology.md`
exists. Preserve or make this initialization rule explicit during refactor.

`GraphEngine` builds:

- one topic node for each exact `FiveWs.to_key()`;
- file nodes with content/date/turn;
- `topic-file` edges;
- tag nodes and `tag-topic` edges;
- one-directional `similarity` edges between topic pairs sharing at least
  three nonempty, non-system 5W categories.

`OntologyGraph.resolve()` accepts an exact path or a unique/nonunique suffix;
the current writer simply takes the first match when multiple paths resolve.

Potential cleanup item: `GraphEngine.build()` does not attach
`Note.extra_tags` to file-node attributes, but retrieval metadata tries to
read `extra_tags` from the file node. That metadata is therefore normally
empty.

## 7. TagGraph retrieval

### `src/methods/tag_graph/retrieval.py`

There are two additive scoring paths:

1. **Tag/ontology path**
   - tokenize query;
   - classify tokens appearing in more than `max(3, 15% of files)` as generic
     for tag matching;
   - match explicit hashtags, full leaf phrases, or leaf tokens;
   - skip `#who/me` and tags containing `system/`;
   - expand matched tags up/down the ontology by BFS to distance 2;
   - walk `tag -> topic -> file`;
   - add `1 / (distance + 1)` per match.
2. **Optional TF-IDF content path**
   - compute per-case document frequency over file tokens;
   - use smoothed `idf = log((N+1)/(df+1)) + 1`;
   - add matched query-token IDF divided by total query-token IDF.

Scores are multiplied by:

```text
1 / (1 + 0.1 * log(1 + effective_age_days))
```

where same-day turn number slightly breaks ties.

Important semantic differences:

- `TagGraph.query()` calls `GraphEngine.search()` with the method default
  `use_tfidf=True`.
- the evaluation method named `tag_graph` explicitly sets
  `use_tfidf=False`;
- the evaluation method `tag_graph_tfidf` explicitly sets it to `True`.

Do not “simplify” these defaults without updating tests, CLI names, paper
results, and documentation.

Reproducibility concern: retrieval uses `date.today()`, so recency scores
change as wall-clock time advances. If this is refactored, inject an
evaluation date and version the scoring semantics.

### `src/methods/tag_graph/prompts.py`

This module now has two roles:

- legacy re-exports of the canonical four-pass ingestion prompts;
- baseline single-pass extraction formatting plus retrieval prompt wrapping.

`format_response()` parses the already-generated extraction JSON.
`wrap_notes()` produces two chat messages: a system message containing
source/score/content blocks, and the original question as the user message.

Do not move the four-pass prompt constants back here. Architecture docs and
imports define `src/methods/tag_graph/ingestion/prompts.py` as canonical.

## 8. AdaptiveGraph retrieval

### `src/methods/adaptive_graph/graph.py`

`AdaptiveGraph` subclasses `TagGraph`, so storage, note parsing, ontology, and
ingestion are identical. It replaces `engine.search` at runtime with the
adaptive retriever.

### `src/methods/adaptive_graph/retrieval.py`

The algorithm:

1. creates a unified directed transition graph containing all ontology, tag,
   topic, and file nodes;
2. makes ontology and knowledge-graph edges bidirectional;
3. adds forward chronological edges between file nodes sorted by date/turn;
4. gives each outgoing edge uniform probability;
5. seeds a restart vector with matched specific tag nodes and TF-IDF content
   overlap on files;
6. falls back to a uniform restart vector if the query has no seeds;
7. performs 20 power iterations with `alpha = 0.85`;
8. ranks file nodes by final probability.

The implementation duplicates basic token/tag-leaf logic from TagGraph rather
than importing the helpers. Consolidation is reasonable only if regression
tests prove the retrieval scores remain the same.

The threshold is `0.0` and comparison is `>=`, so zero-probability files can
be included if there is remaining result capacity. This may be intentional
for stable full-depth result lists; decide explicitly before changing it.

## 9. Four-pass ingestion semantics

Canonical package: `src/methods/tag_graph/ingestion/`.

### Data flow

```text
TurnInput
  -> Pass 1: user concept extraction
  -> Pass 2: assistant concept extraction (skipped if empty)
  -> assign u1/u2... and a1/a2... candidate IDs
  -> Pass 3: map every candidate exactly once to category + hierarchical tag
  -> enrich mappings with original candidate content/type
  -> Pass 4: prune, deduplicate, and canonicalize proposed mappings
  -> final deterministic validation
  -> TurnIngestionResult
```

If Passes 1 and 2 yield no candidates, Passes 3 and 4 are skipped and
`has_memory_worthy_content=False`. The benchmark ingestion runner still saves
the interaction, using the extra tag
`system/no_memory_worthy_content`.

### Module responsibilities

- `contracts.py`: frozen `TurnInput`, `StageStatus`, and
  `TurnIngestionResult`.
- `concepts.py`: formats Pass 1/2 prompts, validates source-grounded evidence,
  filters invalid concepts, and assigns candidate IDs.
- `mapping.py`: runs Pass 3 and requires exact one-to-one candidate coverage.
- `pruning.py`: runs Pass 4 and returns six category lists plus metrics.
- `pipeline.py`: sequences all four passes and defines skip/empty behavior.
- `stage_runner.py`: cache lookup, provider retry, JSON extraction,
  validation retry, failed-response artifacts, and fatal error handling.
- `validation.py`: normalization/repair plus strict structural rules.
- `prompts.py`: approximately 1,600 lines of prompt constants and formatters.
  Exact prompt text is fingerprinted in manifests.
- `circuit_breaker.py`: thread-safe run-wide structural-failure counts and
  cooperative cancellation.
- `errors.py`: method-level structural error types.

### Validation invariants

- Concept evidence must be an exact normalized token sequence from the
  current source. Ellipses can join ordered noncontiguous evidence segments.
- Evidence copied only from history is stripped.
- Concept extraction gets a soft-final policy, but a response where all
  generated concepts are malformed/unsupported still fails.
- Tag paths are lowercase-compatible ASCII after transliteration, contain
  2–4 nonempty slash-separated components, and cannot contain category
  prefixes.
- Category/type combinations reject obvious mistakes such as a tool as
  `where` or a location as `who`.
- Pass 3 must map every candidate exactly once.
- Pass 4 may remove or merge mappings, may not expand beyond the proposed
  count, and may not remove everything when proposals exist.

### Retry layers

Do not merge these layers casually:

1. provider-request retry inside `generate_with_provider_retry`;
2. structural/validation retry inside `IngestionStageRunner`;
3. immediate whole-case retry in `run_case_with_retry`;
4. optional deferred rounds in `run_cases_until_complete`.

Validation retries raise temperature by 0.3 each failure and may increase
max tokens. Raw invalid outputs are preserved beside the relevant cache file.

The structural failure tracker counts failures across a run and can trigger a
fatal cooperative cancellation after its threshold. Authentication/fatal
quota errors also abort the run.

Deferred mode intentionally has no maximum round count. Eligible structural
and transient case failures continue through cooled-down rounds until success
or an external stop; deterministic failures become terminal. Defaults are
120 seconds initial wait, 2x backoff, 600 seconds maximum wait.

## 10. LLM layer

Canonical package: `src/llm/`.

- `base.py`: `LLMResponse`, abstract `LLMClient.generate()`, and message-list
  to string formatting.
- `factory.py`: provider names, default models, environment-key lookup, and
  client construction.
- `openai.py`: OpenAI-compatible chat-completions client with JSON mode,
  optional Qwen-style thinking flag, 120-second factory timeout, and SDK
  retries disabled.
- `gemini.py`: legacy `google.generativeai` wrapper.
- `dummy.py`: deterministic prompt-pattern responses used in tests/smoke
  ingestion; it is not a general answer model.
- `retry.py`: provider-exception classification and exponential
  backoff/jitter.
- `parsing.py`: finds JSON objects embedded in noisy model output.
- `errors.py`: stable LLM error taxonomy.

Provider behavior:

- `mock`/`dummy` -> `DummyLLMClient`.
- `gemini` -> default `gemini-3.5-flash`; key from explicit input,
  `GEMINI_API_KEY`, or `GOOGLE_API_KEY`.
- `openai` -> default `gpt-4o-mini`; key from explicit input or
  `OPENAI_API_KEY`.
- `lmstudio` -> default `qwen2.5-coder-7b-instruct`, URL
  `http://localhost:1234/v1`, placeholder key.
- `vllm` -> explicit model required; URL must generally be supplied.

The OpenAI provider defaults to the project-specific
`https://ellm.nrp-nautilus.io/v1`, not the public OpenAI endpoint.

Gemini configuration is process-global in the legacy SDK, so the ingestion
runtime explicitly rejects multiple Gemini keys. Other providers create one
client per worker and pin each worker to an authentication slot.

## 11. Benchmark-neutral contracts

Canonical package: `src/evaluations/benchmarking/`.

### `contracts.py`

Core frozen dataclasses:

- `BenchmarkInteraction`: stable interaction/source IDs, user/assistant text,
  actual/synthetic timestamp, note date, optional session and ordinal,
  metadata.
- `BenchmarkCase`: benchmark name, case ID/display name, ordered
  interactions, metadata.
- `RelevanceAnnotation`: source IDs, expected substrings, evidence IDs.
- `BenchmarkQuery`: question, gold answer/type, relevance, metadata.
- `RetrievedNote`: materialized file, rank, score, source identity, metadata.
- ingestion result shapes at interaction/case level.
- evaluation result shapes at query/case level, including separate retrieval
  and answer errors.

### Other shared modules

- `adapter.py`: abstract/default benchmark adapter operations plus capability
  detection for case/query loading.
- `registry.py`: normalized adapter-name registration with conflict checks.
- `capabilities.py`: supported ingestion/evaluation/rendering modes:
  - LongMemEval: four-pass, full retrieval + answer evaluation.
  - ATANT: four-pass and legacy, retrieval only.
  - LoCoMo: four-pass, three rendering modes, retrieval only.
- `evaluation_profiles.py`: retrieval depth, result limit, cutoffs,
  deduplication, answer context, policies, and output columns per benchmark.
- `note_identity.py`: deterministic date/ordinal prefix rules.
- `runtime_contracts.py`: case-attempt and run-summary dataclasses.
- `errors.py`: benchmark/adapter/registry error taxonomy.
- `__init__.py`: public shared exports plus lazy deprecated workflow exports.
  The `__getattr__` compatibility behavior is tested.

## 12. Dataset adapters and relevance semantics

Canonical package: `src/evaluations/benchmarks/`.

### LongMemEval (`longmemeval.py`)

- Input is a JSON array; each record is one question/case.
- Session IDs, dates, and session lists are padded if lengths differ.
- Sessions are sorted by full parsed datetime plus original order.
- Turns are paired user/assistant in steps of two.
- Unicode format characters are removed.
- Empty user turns are skipped, but reserved ordinal slots can still reflect
  their original positions.
- Case directory name is exactly the question ID.
- One query belongs to each case.
- Relevance is source session ID membership.
- Gold relevance count is the number of unique answer session IDs.
- Evaluation deduplicates retrieved notes by source/session ID.
- Default evaluation depth is 40.

Two note identity modes exist:

- `compact_v0`: legacy evaluation renumbers only actual interactions;
- `reserved_slots_v1`: uses adapter-supplied ordinals and preserves reserved
  positions.

Manifests and explicit CLI overrides prevent accidental mixing.

### ATANT (`atant.py`)

- Input is JSONL.
- Optional split is `core` or a `stress...` name.
- Relative narrative times map to dates anchored at Monday 2026-01-05.
- Empty user batches are skipped.
- Output directory is `<story_id padded to 3>_<story slug>`, with
  `story_<id>` accepted as a legacy name.
- Each verification question stores one or more `expected_contains` strings.
- A note is relevant only if it contains **all** expected substrings,
  case-insensitively.
- Gold relevance count is unknown (`None`), so MRR/Hit@K are meaningful but
  Recall@K has no denominator.
- Answer generation is forcibly disabled by capabilities.

ATANT `legacy` is a separately registered, single-pass ingestion path retained
only for reproducing older results. It rejects slicing, concurrency,
refresh-cache, custom retries, deferred retries, and multiple keys.

### LoCoMo (`locomo.py`)

- Input is a JSON array of conversation samples.
- Session keys are sorted numerically.
- Each utterance becomes an interaction; native `dia_id` is the source ID.
- Duplicate native evidence IDs in a case are rejected.
- Session dates are parsed from English date strings; failure uses a
  deterministic synthetic fallback date.
- Text and image captions are represented through metadata.
- Output directory is `<source index padded to 3>_<sanitized sample id>`.
- Queries come from each sample’s `qa` list.
- Relevance is evidence/dia ID membership after compatibility
  unqualification.
- Answer generation is currently forcibly disabled.

Rendering modes:

- `raw_text`: plain utterance text; caption-only turns become a generic image
  placeholder.
- `speaker_text`: speaker-prefixed text; caption-only turns record that an
  image was shared.
- `speaker_caption` (default): includes speaker, text, and available image
  caption. This is caption-augmented text, not actual visual reasoning.

## 13. Ingestion orchestration

Canonical package: `src/evaluations/ingestion/`.

### Registration and dispatch

Three separate concepts must remain distinct:

1. adapter registry: dataset loading and relevance;
2. benchmark capabilities: supported/default modes;
3. ingestion-spec registry: `(benchmark, mode) -> runtime callable`.

`benchmark_bootstrap.py` registers built-in adapters and ingestion specs
idempotently. `builtin_specs.py` is the only place that imports all concrete
benchmark runtimes for registration.

`runtime.py` builds a worker-scoped LLM client provider, normalizes API-key
slots, creates `IngestionRuntimeContext`, and dispatches to the registered
runtime.

### Generic case ingestion

`runner.py` (`BenchmarkIngestionRunner`) is benchmark-neutral:

1. validates case identity and creates the output directory;
2. creates one store and one four-pass pipeline for the case;
3. renders each canonical interaction;
4. resolves deterministic note ordinal/prefix;
5. skips an existing matching note when resuming;
6. runs the four-pass pipeline;
7. saves candidate-free turns with a system tag;
8. writes the note;
9. aggregates pass metrics and reports progress.

History is only the previous successfully handled rendered interaction, not
the full conversation.

### Supporting modules

- `protocols.py`: structural protocols for pipelines, stores, renderers, and
  progress reporters.
- `rendering.py`: default interaction renderer and rendered contract.
- `locomo_rendering.py`: LoCoMo-specific modes.
- `formatting.py`: history, saved conversation Markdown, and response JSON.
- `pipeline_factory.py`: joins case cache/artifact resources to the
  method-level four-pass pipeline; implements default/no-cache/refresh-cache.
- `taggraph_store.py`: evaluation-owned adapter around file-backed TagGraph.
- `cache.py`: SHA-1-named per-case JSON responses. New cache identity includes
  provider, model, pipeline version, stage, rendering mode, and prompt.
- `artifacts.py`: saves invalid raw responses beside cache entries.
- `manifest.py`: versioned corpus provenance, prompt hashes, secret-free
  configuration fingerprints, atomic writes, and strict resume validation.
- `diagnostics.py`: scans note/ontology structure and tag-depth statistics.
- `metrics.py`: extraction metric aggregation.
- `retry.py`: immediate case retry.
- `concurrent_runtime.py`: stable input-order results, dynamic worker
  assignment, fatal cancellation, sequential/concurrent parity.
- `deferred_runtime.py`: round scheduler for eligible failed cases.
- `failure_policy.py`: defer/terminal/fatal classification.
- `llm_clients.py`: lazy one-client-per-worker mapping to authentication slots.
- `errors.py`: fatal-run and client-creation boundaries.
- `output.py`: semantic ingestion-output protocol and no-op implementation for
  library callers.
- `terminal_output.py`: the unified CLI's thread-safe stdout/stderr owner,
  including TTY dashboard rendering and ANSI-free redirected output.
- `specs.py`, `spec_registry.py`, `builtin_specs.py`: registered runtime
  contracts.

### Benchmark runtime modules

- `longmemeval_runtime.py` (about 670 lines)
- `atant_runtime.py` (about 510 lines)
- `locomo_runtime.py` (about 535 lines)
- `atant_legacy_runtime.py` (about 210 lines)

The four-pass runtimes now report progress through the shared
`IngestionOutput` contract. They retain benchmark-specific progress text but
no longer own terminal locks, ANSI cursor control, or stdout/stderr. Deferred
retry messages and TagGraph diagnostics use the same output owner, while
per-case `ingestion.log` files remain separate persistent artifacts.
LongMemEval worker status includes session-relative turn totals, the active
four-pass stage, provider and validation attempt counters, and monotonic
per-pass elapsed time. The terminal renderer records state changes immediately,
coalesces visible redraws to a maximum of four per second, and
refreshes elapsed timers every five seconds in interactive multi-worker runs.
It fits rows to terminal width by compacting separators and optional stage
words before using middle ellipsis, preserving the counters and timer suffix.
An overall bar is turn-weighted across the immutable selected-work plan, with
exact case/session/turn counters. Turn settlement is keyed by case and
interaction ID, so case retries and resume callbacks do not double count.
Successful and terminally failed cases settle any remaining descendants; the
bar therefore reaches 100% when a run finishes. Pass-level provider and
validation attempts remain visible only in worker rows and do not distort the
overall percentage.

The runtimes still duplicate manifest, case-retry, worker, and per-case log
setup. Those are the remaining high-value consolidation targets. Keep
benchmark-specific pieces: output naming, rendering, progress text, manifest
modality, and compatibility entry points. Extract only behavior already
proven identical by characterization tests.

LongMemEval also retains older programmatic functions (`process_one_case`,
retry wrappers, and note/session mapping) for compatibility. Search tests and
`docs/compatibility_manifest.md` before removing them.

## 14. Evaluation orchestration

Canonical package: `src/evaluations/evaluation/`.

### Retrieval adapters

- `retrievers/taggraph.py`: constructs/refreshed `TagGraph`, searches raw
  engine, emits filename + score.
- `retrievers/adaptive_graph.py`: same for `AdaptiveGraph`.
- `retrievers/callable.py`: adapts a custom function.
- `retriever_factory.py`: recognizes `tag_graph`, `tag_graph_tfidf`, and
  `adaptive_graph`.

The raw engine is used instead of `Base.query()` so evaluation can preserve
rank, score, and filename.

### Note/source identity

`note_index.py` maps deterministic filename prefixes back to interaction and
source IDs. Evaluation rejects paths containing subdirectories or traversal,
reads note text from the selected case directory, and applies the source
identity before asking the benchmark adapter whether a hit is relevant.

### Runner behavior

`runner.py`:

- validates case/query/adapter identity;
- retrieves at profile depth;
- materializes notes and handles missing files per policy;
- optionally deduplicates by source ID;
- optionally limits result count;
- delegates relevance to the adapter;
- computes MRR, Hit@K, and Recall@K;
- optionally generates an answer from the first `answer_context_limit` notes;
- computes SQuAD-style token F1 and exact match;
- records retrieval and answer failures separately when policy is `record`;
- aggregates successful metrics at case level.

### Profiles

- LongMemEval: depth 40, deduplicate by source, answer context 5.
- ATANT: depth 5, no source dedup, retrieval only.
- LoCoMo: depth 5, no source dedup, retrieval only.
- All use cutoffs 1/3/5 and record/skip error policies.

### Other modules

- `protocols.py`: retriever/generator/scorer protocols.
- `retrieval_metrics.py`: MRR, Hit@K, unique-source Recall@K.
- `answer_generation.py`: SQuAD-style context prompt.
- `answer_metrics.py`: normalized token F1 and exact match.
- `aggregation.py`: overall and question-type means.
- `serialization.py`: atomic CSV and detailed JSON writing.
- `provenance.py`: validates manifests across all selected case directories
  and resolves corpus mode/rendering/model/provider/identity.
- `runtime.py`: a programmatic convenience path for selected-case evaluation.

Provenance fallback is deliberate: manifest-less ATANT is treated as legacy;
other missing provenance is unknown. Mixed corpora can be rejected according
to `CorpusCompatibilityPolicy`.

## 15. Canonical CLIs

### Ingestion

Entry point:

```bash
memory-ingest ...
```

Required:

- benchmark: `longmemeval`, `atant`, or `locomo`;
- dataset path;
- output root;
- provider: `gemini`, `openai`, `vllm`, `lmstudio`, or `mock`.

Important options:

- split/limit/start/end case selection;
- model and provider URL;
- workers **per authentication slot**;
- repeated `--api-key`;
- mode and rendering mode;
- default/disabled/refresh cache;
- provider/validation/case attempt counts;
- optional retry-until-complete and deferred timing;
- disabling OpenAI-compatible JSON mode.

With no explicit keys there is one default-auth slot. With N explicit keys,
total workers are `N * --workers`. Work is dynamically scheduled; cases are
not statically partitioned by key. Keys and worker counts do not enter the
semantic manifest fingerprint.

### Evaluation

Entry point:

```bash
memory-evaluate ...
```

Required:

- benchmark, dataset, pre-extracted root, CSV output;
- retrieval method.

Important options:

- optional detailed JSON;
- case and query filtering;
- retrieval depth, result limit, answer context limit;
- retrieval-only mode;
- answer LLM configuration;
- explicit provenance and note-identity overrides.

`--k` is a compatibility alias that sets result limit and answer-context
limit if those are otherwise unset. It does **not** change raw retrieval
depth.

Evaluation writes:

- the requested CSV;
- optional detailed JSON;
- `<csv filename>.metadata.json` with corpus provenance.

### Deprecated wrappers

- `offline_eval.py` -> `evaluate_benchmark`
- `atant_to_taggraph.py` -> `ingest_benchmark`
- `longmemeval_to_taggraph.py` -> `ingest_benchmark`

They are intentionally thin argument translators that print visible
warnings. Do not add new logic to them. Their retention/removal conditions are
documented in `docs/evaluation_compatibility.md` and
`docs/compatibility_manifest.md`.

## 16. OpenClaw status

### Python side

`src/methods/openclaw/graph.py` is only a `Base`-shaped stub. Both
`remember()` and `query()` raise `NotImplementedError`.

### TypeScript side

`src/methods/openclaw/` contains a substantial vendored slice of OpenClaw’s
memory host SDK:

- top-level facade files (`engine-*.ts`, `runtime-*.ts`, `query.ts`,
  `status.ts`, `multimodal.ts`, `secret.ts`) re-export focused host APIs;
- `host/internal.ts`: file discovery, Markdown/multimodal entries, chunking,
  hashing, cosine/concurrency helpers;
- `host/backend-config.ts`: built-in versus QMD configuration, paths, limits;
- `host/embeddings*.ts` and related files: local/remote providers, input
  limits, normalization, retries, batch APIs;
- `host/sqlite*.ts`, `memory-schema.ts`: SQLite/FTS/vector storage support;
- `host/session-files.ts`: session transcript filtering, redaction, mapping;
- `host/query-expansion.ts`: multilingual keyword extraction;
- `host/qmd-*.ts`: QMD process, scope, and result parsing;
- `host/openclaw-runtime-*.ts`: local stand-ins for OpenClaw configuration,
  logging, agent/session/plugin, networking, CLI, and memory contracts;
- `host/read-file*.ts`: safe bounded memory reads;
- `host/multimodal.ts`: file classification and settings;
- batch/HTTP/secret/status utilities and 22 Vitest test files.

This TypeScript tree is not runnable standalone in the current repository:

- there is no `package.json`, lockfile, `tsconfig.json`, or Vitest config;
- it depends on `@openclaw/fs-safe`;
- Python tests neither compile nor execute it;
- there is no subprocess bridge or Python adapter.

Treat it as vendored reference code until a concrete integration strategy is
chosen. The old `MIGRATION.md` recommends an external OpenClaw checkout and
subprocess CLI; the current tree instead vendors code locally. Reconcile that
decision before refactoring the TS files.

## 17. A-MEM status

`src/methods/A-mem-sys/` is a vendored independent project, not integrated
with the maintained package.

- The hyphenated directory cannot be imported as
  `src.methods.A-mem-sys` in normal Python syntax.
- Its examples assume `agentic_memory` is installed/on `PYTHONPATH`.
- `AgenticMemorySystem` stores rich `MemoryNote` objects, asks an LLM to
  generate metadata and evolve links, and uses `ChromaRetriever`.
- `ChromaRetriever` embeds content plus context/keywords/tags in an in-memory
  Chroma collection.
- LLM backends include OpenAI, Ollama, SGLang, and OpenRouter through
  LiteLLM/HTTP.
- It has its own tests under `src/methods/A-mem-sys/tests`, but `pytest.ini`
  excludes them because active test discovery is restricted to `tests/`.
- Its dependencies (`chromadb`, `sentence-transformers`, `rank-bm25`,
  `scikit-learn`, `transformers`, `litellm`, and others) are absent from
  `src/requirements.txt`.
- `src/main.py` explicitly raises rather than trying to construct it.

Before integration:

1. decide whether to vendor, package, or use it as an external dependency;
2. rename/move to an importable package;
3. isolate its heavyweight optional dependencies;
4. write a `Base` or raw-retriever adapter;
5. define persistence (current Chroma setup is not aligned with
   file-per-case TagGraph storage);
6. move/add tests under the active suite.

The included `PR_REVIEW_ANALYSIS.md` and `MERGE_PR4_SUMMARY.md` describe the
vendored project’s own historical PR work, not this repository’s integration
state.

## 18. Tests and fixtures

The active suite is split by intent:

- `tests/architecture/`: package ownership, import direction, compatibility,
  allowed module layout, retry ownership, and clean fresh-process imports.
- `tests/llm/`: factory defaults/errors, noisy JSON parsing, error taxonomy,
  retry classification/backoff.
- `tests/methods/tag_graph/`: tag normalization, note/ontology round trips,
  graph construction/retrieval, and four-pass prompt/validation/cache/retry
  behavior.
- `tests/methods/adaptive_graph/`: adaptive retrieval behavior.
- `tests/evaluations/benchmarking/`: shared contracts, runners, metrics,
  manifests, provenance, note identity, filesystem integration, and
  characterization of prior behavior.
- `tests/evaluations/benchmarks/`: each adapter, parity with legacy loaders,
  baseline-system tests, four-pass system tests, and compatibility wrappers.
- `tests/evaluations/ingestion/`: multi-key secrecy/assignment, concurrent and
  deferred runtimes, failure policy, prompt fingerprints, runtime specs.
- `tests/evaluations/retrievers/`: method adapter/factory behavior.
- `tests/tools/`: LongMemEval exporter.
- `tests/fixtures/`: minimal benchmark files plus larger golden structures.

When moving a module, search architecture tests first. Many tests inspect
source imports and exact file layout with `ast`, so a behaviorally equivalent
move can still violate the intended architecture.

## 19. Tools, notebooks, references, and artifacts

### Maintained tools

`tools/longmemeval/raw_loader.py` provides compatibility dataclasses
(`Turn`, `Session`, `TestCase`) while reusing canonical LongMemEval parsing.

`tools/longmemeval/export_markdown.py` destructively recreates
`data/longmemeval/<dataset>/basic/` and writes one YAML-frontmatter Markdown
file per raw session. Its deletion is scoped to that derived output
directory.

### Historical notebooks/scripts

The ignored `notebooks/` directory records useful research reasoning and old
experiments, but nearly every Python script is stale:

- hard-coded root is `/Users/tree/Programming/research/memory_retrieval`,
  which is not the current repository path;
- many write to the removed `src/evaluations/results` directory instead of
  `artifacts/evaluation_results`;
- several import functions removed from deprecated wrappers;
- several import renamed private helpers such as `_query_tokens`;
- some monkey-patch retrieval internals.

Use the Markdown reports for historical hypotheses and results, not as
current API documentation. In particular:

- `research_notes.md` and `workshop_paper_outline.md` explain the retrieval
  algorithms and prior result interpretations;
- `failed_case_report.md` and `failure_analysis_report.md` categorize
  ingestion misses versus retrieval misses;
- the Python scripts compare stopword, TF-IDF, and adaptive variants or
  aggregate old CSVs.

The notes contain stale claims: OpenClaw is described as implemented when the
Python class is a stub, and some notes claim graph rebuild on every remember
although the active benchmark store keeps the engine in memory per case.

### References

The ignored `references/` directory is legacy/reference material:

- older main/orchestrator code;
- a previous evaluation harness with sweeps, judging, OpenClaw baseline,
  pretagging, and adapter experiments;
- older method tests;
- hundreds of extracted ontology files under `references/data`.

New production code must not import from `references/`.

### Research artifacts

Tracked raw CSVs are evidence, not test fixtures or runtime state. Curated
summary CSVs are derived comparisons. New runs should write to
`artifacts/evaluation_results/raw/` or an explicitly supplied external path,
never under `src/`.

## 20. Known inconsistencies and refactor candidates

These are observations, not permission to change all of them at once.

### High priority

1. **Package/install story**
   - project metadata now supports editable installation, but the historical
     top-level package is still named `src`;
   - dependencies are unpinned and do not yet separate optional backends;
   - `src/requirements.txt` duplicates the canonical project dependencies.
2. **Public method contract**
   - `Base.query()` returns answer-prompt messages;
   - evaluation needs ranked hits and bypasses it;
   - alternative methods do not really conform.
3. **Repeated benchmark runtimes**
   - LongMemEval, ATANT, and LoCoMo duplicate orchestration around a generic
     runner.
4. **Alternative backend status**
   - OpenClaw and A-MEM occupy much source space but are not runnable through
     the advertised backend selector.
5. **Documentation drift**
   - top-level README is empty;
   - MIGRATION and ignored paper notes describe earlier plans/paths.

### Medium priority

6. Inject a clock/reference date into retrieval for reproducible temporal
   scores.
7. Centralize duplicated token/tag matching only with score-regression tests.
8. Preserve extra tags on graph file nodes if downstream metadata needs them.
9. Replace `assert`-based input checks in `TagGraph.remember()` with explicit
   exceptions.
10. Make TagGraph engine initialization/lazy refresh explicit.
11. Decide whether `AdaptiveGraph` should emit zero-score files.
12. Define whether query result depth, serialized result count, and answer
    context count should remain three distinct controls.

### Repository hygiene

13. Decide whether tracked ZIP snapshots are necessary; they duplicate source
    and contain caches/macOS metadata.
14. Move one-off operational scripts behind `if __name__ == "__main__"` and
    document their targets.
15. Either modernize ignored experiment scripts or mark/archive them clearly.
16. Add a TypeScript build/test manifest only if the OpenClaw code is intended
    to become maintained.

## 21. Safe refactor order

Use small stages and run the full suite after each stage.

### Stage 1: clarify without changing behavior

- expand the top-level README using this document;
- make optional dependency groups explicit;
- decide whether to retain or migrate the historical `src` package name;
- label OpenClaw/A-MEM as experimental or reference-only.

### Stage 2: stabilize public contracts

- introduce an explicit ranked-hit protocol separate from answer prompt
  construction;
- adapt TagGraph/AdaptiveGraph evaluation through that protocol;
- retain compatibility wrappers around old `Base.query()` behavior;
- add contract tests before moving implementations.

### Stage 3: consolidate ingestion runtimes

- identify byte-for-byte common setup across the three four-pass runtimes;
- extract shared manifest/case execution/summary helpers;
- keep progress renderers and benchmark-specific policies separate;
- use existing characterization tests as the acceptance criteria.

### Stage 4: deterministic retrieval cleanup

- inject reference date;
- unify duplicate token helpers if desired;
- explicitly specify tie-breaking and zero-score behavior;
- version any scoring changes and do not compare new scores directly to old
  paper artifacts without labeling them.

### Stage 5: alternative backends

- choose OpenClaw integration strategy;
- choose A-MEM packaging/persistence strategy;
- add each backend to the ranked-hit protocol and active tests;
- only then enable it in `src/main.py` and CLI choices.

## 22. Checklist for every refactor change

Before editing:

- identify whether the target is maintained, compatibility, vendored, ignored
  research, or generated output;
- search tests for the module/function/file format;
- check `docs/evaluation_compatibility.md` and
  `docs/compatibility_manifest.md`;
- preserve user changes to ZIP archives and local ignored data.

After editing:

```bash
pytest -q
git status --short
```

Also verify as relevant:

- ingestion and evaluation `--help`;
- fresh-process imports used by architecture tests;
- manifest read/write and prompt hashes;
- note filename/source mapping;
- a minimal mock ingestion;
- a minimal retrieval-only evaluation;
- no generated CSV under `src/`;
- no API keys in representations, logs, manifests, caches, or artifacts.

Do not combine a package move, prompt change, note-format change, retrieval
score change, and compatibility removal in one refactor. Each affects a
different reproducibility boundary and needs its own testable migration.
