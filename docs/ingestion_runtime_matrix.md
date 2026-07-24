# Benchmark ingestion runtime matrix

Stage 9 centralizes case-level concurrency while leaving benchmark behavior in
the benchmark-specific runtime modules.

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

The shared runtime owns executor lifecycle, worker IDs, completion collection,
failure policy, deterministic result ordering, and summary construction. It
does not import benchmark adapters, renderers, manifests, or extraction
pipelines. Benchmark runtimes provide a case callback and progress callbacks.

ATANT legacy ingestion remains separate because it preserves the historical
single-pass extraction path for result reproducibility.
