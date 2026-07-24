# Evaluation compatibility policy

The evaluation framework distinguishes public commands, temporarily supported
compatibility interfaces, and internal Python modules.

## Canonical public interfaces

These are the supported commands for new runs:

```bash
python -m src.evaluations.ingest_benchmark
python -m src.evaluations.evaluate_benchmark
```

## Deprecated but supported interfaces

The following commands remain available through the current paper reproduction
cycle:

| Deprecated interface | Canonical replacement | Reason retained |
| --- | --- | --- |
| `src.evaluations.offline_eval` | `src.evaluations.evaluate_benchmark` | Existing external commands may still use the old evaluation flags. |
| `src.evaluations.atant_to_taggraph` | `src.evaluations.ingest_benchmark` | Existing ATANT commands require argument translation. |
| `src.evaluations.longmemeval_to_taggraph` | `src.evaluations.ingest_benchmark` | Existing LongMemEval commands and helper imports are used for experiment reproduction. |
| `BenchmarkEvaluationProfile` | `EvaluationProfile` | Direct type alias retained for one compatibility cycle. |
| Lazy workflow exports from `src.evaluations.benchmarking` | Canonical workflow subpackages | Existing public-API contract; lazy resolution prevents circular imports. |
| ATANT `legacy` ingestion mode | ATANT `four-pass` for new runs | Retained solely to reproduce prior single-pass results. |

Deprecated CLIs emit one visible warning on stderr, translate documented old
arguments, and delegate to the canonical CLI. They contain no ingestion or
evaluation engine implementation.

LongMemEval helper imports remain temporarily available from
`src.evaluations.longmemeval_to_taggraph`. Their adapter implementation and
historical structural-failure state live under
`src.evaluations.compatibility.longmemeval_helpers`. They are retained because
current reproduction tests exercise the historical call signatures; they are
not recommended for new code.

## Internal interfaces

Python paths below the workflow packages are internal unless explicitly listed
above. Renamed paths such as `benchmarking.ingestion_runner`,
`evaluation_runtime`, and `ingestion_cache` receive no import shim. New code
should import canonical modules under `evaluations.ingestion`,
`evaluations.evaluation`, and `evaluations.benchmarking`.

The shared contract objects exported directly from
`src.evaluations.benchmarking` are canonical. Its workflow runner and renderer
names are deprecated lazy aliases retained by an existing public-API contract;
new code should import their canonical workflow modules.

Deprecated CLIs and aliases may be removed after repository scripts, notebooks,
and documented experiment commands use canonical interfaces and the current
paper reproduction cycle has ended.
