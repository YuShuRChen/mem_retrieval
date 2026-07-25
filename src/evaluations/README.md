# Evaluations

This package runs benchmark ingestion and retrieval/answer evaluation for
LongMemEval, ATANT, and LoCoMo.

## Public commands

```bash
PYTHONPATH=. python -m src.evaluations.ingest_benchmark --help
PYTHONPATH=. python -m src.evaluations.evaluate_benchmark --help
```

The deprecated `offline_eval`, `atant_to_taggraph`, and
`longmemeval_to_taggraph` commands remain available for the current paper
reproduction cycle. See
[`docs/evaluation_compatibility.md`](../../docs/evaluation_compatibility.md)
for supported aliases, internal-import policy, and removal criteria.

ATANT `legacy` ingestion exists only to reproduce prior single-pass results.
Use four-pass ingestion for new runs.

## Multi-key ingestion

`--workers` specifies workers per authentication slot. An authentication slot
is each repeated explicit `--api-key`, or one provider/environment default
when no explicit key is supplied.

Environment or provider-default authentication uses one slot:

```bash
PYTHONPATH=. python -m src.evaluations.ingest_benchmark \
  --benchmark longmemeval \
  --dataset data/longmemeval.json \
  --output-root data/longmemeval/tag_graph \
  --provider openai \
  --workers 8
```

This provides one default-authentication slot and eight total workers. One
explicit key also provides one slot and eight total workers:

```bash
PYTHONPATH=. python -m src.evaluations.ingest_benchmark \
  --benchmark longmemeval \
  --dataset data/longmemeval.json \
  --output-root data/longmemeval/tag_graph \
  --provider openai \
  --api-key "$API_KEY_A" \
  --workers 8
```

Repeat `--api-key` to add authentication slots:

```bash
PYTHONPATH=. python -m src.evaluations.ingest_benchmark \
  --benchmark longmemeval \
  --dataset data/longmemeval.json \
  --output-root data/longmemeval/tag_graph \
  --provider openai \
  --api-key "$API_KEY_A" \
  --api-key "$API_KEY_B" \
  --workers 8
```

This provides two slots, eight workers per slot, and sixteen total workers.
Workers 0–7 use the first slot and workers 8–15 use the second. Each worker
remains bound to its authentication slot for the run, while cases are
dynamically assigned to whichever worker becomes available. Keys therefore
need not process equal numbers of cases, and cases are not statically
partitioned into key-specific batches.

Multiple explicit keys are currently supported only for instance-scoped
provider clients. Gemini multi-key ingestion is rejected while the legacy
Gemini SDK wrapper uses process-global configuration.

An authentication, permission, or fatal quota failure from any slot aborts
the complete run. Cases are not reassigned to another slot and failed keys
are not retired while other keys continue. Transient provider failures retain
the normal request and case retry policy.

API keys are used only to construct provider clients. They are not written to
manifests, prompt caches, failed-response artifacts, summaries, note names, or
logs. Changing key count, workers per slot, or total concurrency does not
invalidate caches or resume compatibility. Semantic changes—including model,
rendering mode, pipeline version, and extraction prompt hashes—continue to
invalidate incompatible resumes.

## Package ownership

```text
benchmarks/
    Dataset parsing and benchmark-specific relevance semantics.

benchmarking/
    Shared contracts, capabilities, profiles, note identity, adapter
    registration, and run-summary structures.

ingestion/
    Benchmark ingestion orchestration, rendering, pipeline construction,
    caching, storage, retry, manifests, diagnostics, metrics, concurrency,
    and runtime-spec registration.

evaluation/
    Retrieval and answer evaluation, metrics, serialization, provenance,
    note indexing, answer generation, and retriever adapters.

compatibility/
    Explicitly retained reproduction helpers. New code should not depend on
    this package.
```

Canonical and deprecated CLIs stay at the package root. The top-level
`longmemeval_runtime.py`, `atant_runtime.py`, `atant_legacy_runtime.py`, and
`locomo_runtime.py` contain benchmark-specific ingestion setup; shared case
execution lives in `ingestion/concurrent_runtime.py`.

## TagGraph extraction boundary

These similarly named packages have different responsibilities:

```text
src/evaluations/ingestion/
    Runs extraction across benchmark datasets and owns run artifacts,
    manifests, retries, storage, and concurrency.

src/methods/tag_graph/ingestion/
    Defines four-pass extraction semantics and validates LLM responses for
    one interaction.
```

Evaluation orchestration consumes the TagGraph method. The method package does
not depend on evaluation orchestration.

## Runtime registration

Runtime selection is split across three independent concepts:

```text
adapter registry
    Dataset loading and relevance semantics.

benchmark capabilities
    Supported ingestion/rendering modes and defaults.

ingestion-spec registry
    Maps a validated benchmark + ingestion mode to its runtime callable.
```

Concrete runtime imports are isolated in `ingestion/builtin_specs.py`; dataset
adapters do not own or import runtime callables. Generic provider selection and
client construction live in `src/llm/factory.py`.

## Artifacts

- Ingestion writes one directory per selected benchmark case beneath the
  requested output root. Each case contains notes, `ontology.md`,
  `ingestion_manifest.json`, and `ingestion.log`.
- Prompt-cache JSON and failed-response text artifacts live in the same case
  directory because their lifecycle is tied to that ingestion run.
- Evaluation writes CSV and optional JSON to the CLI-provided output paths.
- Versioned raw research outputs live in
  `artifacts/evaluation_results/raw/`.
- Curated comparison tables live in
  `artifacts/evaluation_results/summaries/`.

The raw result files currently remain tracked as research evidence. New
generated results must never be written beneath `src/`.

## Ingestion retries and failures

Ingestion has three distinct recovery layers:

1. LLM request retries handle transient provider and connection failures.
2. Stage validation retries request a new response when one extraction pass
   returns malformed or structurally invalid output.
3. The run-scoped structural threshold tolerates a bounded number of cases
   whose stage validation attempts are exhausted.

Concept extraction may use its explicit soft-final policy. Mapping (Pass 3)
and pruning/canonicalization (Pass 4) are strict on every attempt: mapping must
cover every candidate exactly once, and pruning must return at least one valid
tag without expanding the proposed mappings.

An ordinary exhausted case is recorded in `failed_case_ids` and other selected
cases continue. Reaching the structural threshold or encountering an
authentication, quota, permission, or provider-configuration failure aborts
the run by raising a fatal exception; fatal runs do not return a
`CaseRunSummary`. Completed nonfatal runs include
`structural_failures_total` and
`structural_failures_by_stage`; detailed responses and tracebacks remain in
case logs and failed-response artifacts.

## Utilities

Raw-session Markdown export is a repository tool rather than evaluation
runtime code:

```bash
PYTHONPATH=. python -m tools.longmemeval.export_markdown --help
```
