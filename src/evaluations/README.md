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

## Utilities

Raw-session Markdown export is a repository tool rather than evaluation
runtime code:

```bash
PYTHONPATH=. python -m tools.longmemeval.export_markdown --help
```
