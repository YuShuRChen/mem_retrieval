# Evaluation compatibility policy

The evaluation framework distinguishes public commands, temporarily supported
compatibility interfaces, and internal Python modules.

## Canonical public interfaces

These are the supported commands for new runs:

```bash
python -m src.commands.ingest_benchmark
python -m src.evaluations.evaluate_benchmark
```

## Deprecated but supported interfaces

The following commands remain available through the current paper reproduction
cycle:

| Deprecated interface | Canonical replacement | Reason retained |
| --- | --- | --- |
| `src.evaluations.offline_eval` | `src.evaluations.evaluate_benchmark` | Existing external commands may still use the old evaluation flags. |
| `BenchmarkEvaluationProfile` | `EvaluationProfile` | Direct type alias retained for one compatibility cycle. |
| Evaluation workflow exports from `src.evaluations.benchmarking` | Canonical evaluation subpackage | Existing public-API contract; lazy resolution prevents circular imports. |

The deprecated evaluation CLI emits one visible warning on stderr, translates
documented old arguments, and delegates to the canonical CLI. Deprecated
ingestion CLIs, helper imports, and legacy ingestion modes are not retained on
this branch.

## Internal interfaces

Python paths below the workflow packages are internal unless explicitly listed
above. Renamed paths such as `benchmarking.ingestion_runner`,
`evaluation_runtime`, and `ingestion_cache` receive no import shim. New code
should import canonical modules under `evaluations.ingestion`,
`evaluations.evaluation`, and `evaluations.benchmarking`.

The shared contract objects exported directly from
`src.evaluations.benchmarking` are canonical. Remaining evaluation workflow
and renderer names are deprecated lazy aliases; new code should import their
canonical workflow modules.

Deprecated CLIs and aliases may be removed after repository scripts, notebooks,
and documented experiment commands use canonical interfaces and the current
paper reproduction cycle has ended.
