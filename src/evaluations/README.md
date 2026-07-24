# Evaluations

Benchmark ingestion and retrieval/answer evaluation for LongMemEval, ATANT, and
LoCoMo.

## Layout

- `ingest_benchmark.py` — unified ingestion CLI.
- `evaluate_benchmark.py` — unified retrieval and answer-evaluation CLI.
- `ingestion/` — benchmark-neutral ingestion orchestration, rendering, caching,
  artifacts, retry, manifests, storage, diagnostics, extraction metrics, and
  the ingestion-spec registry.
- `evaluation/` — retrieval and answer-evaluation runners, metrics, provenance,
  result serialization, answer generation, and retriever adapters.
- `benchmarking/` — contracts, adapter registry, profiles, runtime contracts,
  errors, and note-identity policy shared by both workflows.
- `benchmarks/` — adapters that normalize each dataset into shared contracts.
- `longmemeval_runtime.py`, `atant_runtime.py`, `atant_legacy_runtime.py`, and
  `locomo_runtime.py` — benchmark-specific ingestion runtimes.

`benchmarking/note_identity.py` is intentionally shared: ingestion creates
deterministic note identities, while evaluation uses the same rules to map
retrieved notes back to source interactions. `benchmarking/runtime_contracts.py`
also remains shared for now because all benchmark-specific ingestion runtimes
and their compatibility paths use the same run-summary structures.

The dependency split is:

- `benchmarks/` parses datasets and defines benchmark-specific relevance.
- `benchmarking/` owns shared contracts, the dataset-adapter registry,
  capabilities and defaults, profiles, note identity, and run summaries.
- `ingestion/` executes extraction and manages rendering, storage, retries,
  manifests, caches, artifacts, diagnostics, and extraction metrics. Its
  separate specification registry maps a benchmark and validated ingestion
  mode to a normalized execution runtime.
- `evaluation/` executes retrieval and answer evaluation and owns metrics,
  provenance, serialization, answer generation, and retriever adapters.

Dataset adapters intentionally do not own ingestion runtime callables:

```text
benchmark adapter registry   dataset parsing and relevance semantics
benchmark capabilities       supported modes and defaults
ingestion spec registry      benchmark + mode → execution runtime
```

Generic provider selection and LLM-client construction live in
`src/llm/factory.py`, outside the benchmark framework. Both workflows consume
that factory:

```text
ingestion runtime ─┐
                   ├─→ src/llm/factory.py
evaluation runtime ┘
```

The older `longmemeval_to_taggraph.py`, `atant_to_taggraph.py`, and
`offline_eval.py` entry points remain as compatibility wrappers.

Documented CLI entry points are preserved. Internal module paths are not stable
public APIs unless they are explicitly re-exported.

The compatibility categories, retained aliases, and removal policy are
documented in [`docs/evaluation_compatibility.md`](../../docs/evaluation_compatibility.md).

ATANT legacy ingestion remains available only for reproduction of prior
single-pass results. New ATANT runs should use four-pass ingestion.

## Commands

```bash
PYTHONPATH=. python -m src.evaluations.ingest_benchmark --help
PYTHONPATH=. python -m src.evaluations.evaluate_benchmark --help
```

Deprecated commands retained for the current reproduction cycle are:

```bash
PYTHONPATH=. python -m src.evaluations.offline_eval --help
PYTHONPATH=. python -m src.evaluations.atant_to_taggraph --help
PYTHONPATH=. python -m src.evaluations.longmemeval_to_taggraph --help
```

Ingestion writes one directory per benchmark case, including notes,
`ontology.md`, and an `ingestion_manifest.json`. Evaluation reads those
pre-extracted case directories and writes CSV results, with optional detailed
JSON and provenance metadata.
