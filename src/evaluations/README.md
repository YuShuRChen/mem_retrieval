# Evaluations

Benchmark ingestion and retrieval/answer evaluation for LongMemEval, ATANT, and
LoCoMo.

## Layout

- `ingest_benchmark.py` — unified ingestion CLI.
- `evaluate_benchmark.py` — unified retrieval and answer-evaluation CLI.
- `ingestion/` — benchmark-neutral ingestion orchestration, rendering, caching,
  artifacts, retry, manifests, storage, diagnostics, and extraction metrics.
- `evaluation/` — retrieval and answer-evaluation runners, metrics, provenance,
  result serialization, answer generation, and retriever adapters.
- `benchmarking/` — contracts, adapter registry, profiles, runtime contracts,
  errors, and note-identity policy shared by both workflows.
- `benchmarks/` — adapters that normalize each dataset into shared contracts.
- `longmemeval_runtime.py`, `atant_runtime.py`, `atant_legacy_runtime.py`, and
  `locomo_runtime.py` — benchmark-specific ingestion runtimes.

The older `longmemeval_to_taggraph.py`, `atant_to_taggraph.py`, and
`offline_eval.py` entry points remain as compatibility wrappers.

## Commands

```bash
PYTHONPATH=. python -m src.evaluations.ingest_benchmark --help
PYTHONPATH=. python -m src.evaluations.evaluate_benchmark --help
```

Ingestion writes one directory per benchmark case, including notes,
`ontology.md`, and an `ingestion_manifest.json`. Evaluation reads those
pre-extracted case directories and writes CSV results, with optional detailed
JSON and provenance metadata.
