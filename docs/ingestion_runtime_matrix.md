# Benchmark ingestion runtime matrix

Case-level concurrency is centralized in one generic runtime. Benchmark
presentation policy comes from ingestion profiles, while extraction behavior
and run-scoped state come from the selected ingestion method.

The method has four logical semantic stages; runtime validation, retries, and
post-processing are supporting operations. This matrix describes implementation
behavior, not proof that every archived corpus note used the latest policy.
Use the frozen reference profile and corpus manifests for the ARR paper setting.

| Concern | LongMemEval | ATANT four-pass | LoCoMo |
| --- | --- | --- | --- |
| Case directory naming | Adapter output case name | Adapter output case name | Adapter output case name |
| Interaction renderer | Default renderer | Default renderer | `LocomoInteractionRenderer` selected by rendering mode |
| Worker allocation | Bounded worker-ID pool | Bounded worker-ID pool | Bounded worker-ID pool |
| Case retry policy | `CaseRetryConfig`, transient failures only | `CaseRetryConfig`, transient failures only | `CaseRetryConfig`, transient failures only |
| Run failure policy | Classify case/fatal failures; optional deferred retry | Same | Same |
| Resume behavior | Validate existing manifest and note identity | Validate/write ATANT manifest | Validate rendering mode and modality before LLM calls |
| Manifest metadata | Text, default rendering, `role_aware_messages_v2` identity; historical positional versions remain separate | ATANT four-pass metadata, compact identity | Rendering mode, caption modality, compact identity |
| Progress output | LongMemEval sessions and turns | ATANT story and batch wording | Speaker, session, and modality wording |
| Final summary | Shared case and interaction counts plus extraction metrics | Same | Same |
| Diagnostics | Note tags and extraction metrics | Note tags and extraction metrics | Note tags and extraction metrics |

The shared runtime owns executor lifecycle, worker IDs, manifest coordination,
completion collection, failure policy, deterministic result ordering, and
summary construction. Benchmark profiles provide rendering and note-identity
policy. `FourPassIngestionRun` owns the pipeline, structural-failure state,
decision-audit preflight, prompt identities, and pass-specific metrics.

`src/ingestion/runtime.py` runs ordinary case execution with `fail_fast=False`;
method-classified fatal failures remain fatal, and retry-until-complete uses the
separate deferred-retry path when configured. Exhausting an ordinary case's
transient retry allowance is therefore not universally an immediate run abort.

The former ATANT single-pass ingestion path is absent from this branch.
