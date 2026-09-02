# Benchmark ingestion runtime matrix

Case-level concurrency is centralized in one generic runtime. Benchmark
presentation policy comes from ingestion profiles, while extraction behavior
and run-scoped state come from the selected ingestion method.

| Concern | LongMemEval | ATANT four-pass | LoCoMo |
| --- | --- | --- | --- |
| Case directory naming | Adapter output case name | Adapter output case name | Adapter output case name |
| Interaction renderer | Default renderer | Default renderer | `LocomoInteractionRenderer` selected by rendering mode |
| Worker allocation | Bounded worker-ID pool | Bounded worker-ID pool | Bounded worker-ID pool |
| Case retry policy | `CaseRetryConfig`, transient failures only | `CaseRetryConfig`, transient failures only | `CaseRetryConfig`, transient failures only |
| Run failure policy | Fail fast after exhausted case retries | Fail fast after exhausted case retries | Fail fast after exhausted case retries |
| Resume behavior | Validate existing manifest and note identity | Validate/write ATANT manifest | Validate rendering mode and modality before LLM calls |
| Manifest metadata | Text, default rendering, reserved-slot identity | ATANT four-pass metadata, compact identity | Rendering mode, caption modality, compact identity |
| Progress output | LongMemEval sessions and turns | ATANT story and batch wording | Speaker, session, and modality wording |
| Final summary | Shared case and interaction counts plus extraction metrics | Same | Same |
| Diagnostics | Note tags and extraction metrics | Note tags and extraction metrics | Note tags and extraction metrics |

The shared runtime owns executor lifecycle, worker IDs, manifest coordination,
completion collection, failure policy, deterministic result ordering, and
summary construction. Benchmark profiles provide rendering and note-identity
policy. `FourPassIngestionRun` owns the pipeline, structural-failure state,
decision-audit preflight, prompt identities, and pass-specific metrics.

The former ATANT single-pass ingestion path is absent from this branch.
