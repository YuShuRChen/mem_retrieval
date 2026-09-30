# Documented ingestion interventions

This log records manual, syntax-only interventions applied to published
ingestion artifacts. These interventions are kept separate from the general
four-pass ingestion implementation: they do not change prompts, extraction
rules, ontology semantics, or validation policy.

## Reporting policy

For each intervention, record the benchmark, provider/model, case,
interaction, stage, candidate, original value, corrected value, mechanical
operation, and whether any benchmark question, gold answer, or retrieval
outcome was consulted. Preserve the rejected model responses in the artifact
publication so the correction remains auditable.

Paper results using an intervened corpus should disclose the intervention and
its count. A concise disclosure for the current corpus is:

> One Gemma LongMemEval-oracle case required a documented syntax-only cache
> intervention after 24 successful model responses repeatedly emitted an
> invalid internal slash separator. We collapsed the repeated separator
> without adding or removing semantic tag content; no benchmark question,
> gold answer, or retrieval result was consulted.

## `gemma-longmemeval-oracle-gpt4_e072b769-pass3-u2`

| Field | Value |
| --- | --- |
| Benchmark | `longmemeval_oracle` |
| Provider/model | `openai/gemma` |
| Case | `gpt4_e072b769` |
| Interaction | `answer_c19bd2bf_1:role-v2:msg-0009` |
| Stage | Pass 3 mappings |
| Candidate | `u2`: user tried FreshToDoor a few weeks ago |
| Failure | `empty_path_component` |
| Original tag | `activity/user/tried_//fresh_to_door/few_weeks_ago` |
| Corrected tag | `activity/user/tried_/fresh_to_door/few_weeks_ago` |
| Operation | Collapse repeated internal slash separators to one slash |
| Semantic content added or removed | No |
| Question, gold answer, or retrieval result consulted | No |

Eight deferred case attempts reached this same candidate and stage. Each
attempt made three successful provider calls. The first call emitted six
consecutive slashes and both repair calls emitted two consecutive slashes, for
24 structurally rejected responses in total. All rejected responses remain in
the artifacts archive. The accepted cache entry is derived from the final
response by applying only the operation recorded above; its other seven
mappings are unchanged.

The artifact-side record is stored as `manual_interventions.json` inside the
case archive. The general Pass 3 validator remains strict and continues to
reject empty path components.
