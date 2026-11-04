# LongMemEval method comparison working table

Last reconciled with the stored TagGraph artifacts and cited primary-source
tables on 2026-11-04.

This file is the paper-facing working record for answer accuracy and query-time
token use. It separates results that share a reasonably comparable
GPT-4.1-mini protocol from results reported with different readers or judges.
Numbers should not be copied into the paper without retaining that distinction.

Question types are single-session user (`SSU`), single-session assistant
(`SSA`), single-session preference (`SSP`), multi-session (`MS`), knowledge
update (`KU`), and temporal reasoning (`TR`). Token counts are query-time
averages unless a row says otherwise. They exclude offline memory ingestion.

## Comparable GPT-4.1-mini results

| Method | SSU | SSA | SSP | MS | KU | TR | Overall | Mean query tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full context | 91.43 | 100.00 | 56.67 | 53.38 | 75.64 | 48.12 | 66.20 | 112.25K |
| Naive RAG | 85.71 | 82.36 | 83.33 | 63.91 | 75.64 | 45.86 | 67.20 | 11.93K |
| MemOS | 90.00 | 64.29 | 50.00 | 54.14 | 70.51 | 63.91 | 65.20 | Not reported |
| Mem0 | 95.71 | 50.00 | 90.00 | 69.92 | 74.36 | 62.41 | 71.20 | 2.00K |
| MemoryOS | 94.29 | 89.29 | 100.00 | 67.67 | 80.77 | 54.89 | 74.40 | 9.19K |
| A-Mem | 95.71 | 100.00 | 63.33 | 61.65 | 82.05 | 52.63 | 71.60 | 15.46K |
| RecMem | 95.71 | 96.43 | 86.67 | 65.41 | 75.64 | 68.42 | 76.80 | 5.89K |
| Nemori | 90.00 | 92.90 | 86.70 | 55.60 | 79.50 | 72.20 | 74.60 | Not reported |
| LightMem | 90.00 | 23.21 | 76.67 | 51.13 | 88.46 | 84.21 | 69.60 | Not reported |
| TiMem | 92.86 | 78.57 | 73.33 | 66.92 | 79.49 | 72.93 | 75.80 | 11.36K |
| LycheeMemory | 100.00 | 98.21 | 90.00 | 87.97 | 97.44 | 87.22 | 92.20 | 8.88K |
| **TagGraph, top 12 complete notes** | **98.57** | **98.21** | **73.33** | **73.68** | **94.87** | **81.95** | **85.40** | **7.14K** |

Primary sources: [RecMem](https://arxiv.org/html/2605.16045) and
[LycheeMemory](https://arxiv.org/html/2608.12990). The latter supplies the
standardized baseline table and its own result. Before submission, verify
whether each baseline was rerun or transcribed and describe that provenance in
the caption. The TagGraph row is the completed all-500 descriptive evaluation
from `answer_ranked_top12_all500`; its query-token value is reader prompt plus
reader completion and excludes the evaluation judge, matching the table's
query-time convention. This is a near-comparison, not an identical protocol:
TagGraph uses GPT-4.1-mini as reader and the official GPT-4o binary judge,
whereas the RecMem/LycheeMemory table uses GPT-4.1-mini with GPT-4o-mini as
judge. TagGraph's primary held-out result is reported separately below.

## Results with different evaluation protocols

These are useful reference points, but their reader models, judges, prompts,
or implementations differ from the table above.

| Method | SSU | SSA | SSP | MS | KU | TR | Overall | Reported or estimated query tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| DimMem | 98.57 | 73.21 | 56.67 | 69.17 | 88.46 | 77.44 | 78.20 | Roughly 6–10K; no complete query-token total reported |
| Mnemis | 98.60 | 100.00 | 100.00 | 86.50 | 93.60 | 86.50 | 91.60 | Roughly 25–35K from its retrieved episode/entity/edge counts |
| Hindsight, OSS-120B | 100.00 | 98.20 | 86.70 | 81.20 | 92.30 | 85.70 | 89.00 | Not reported; released recall default is a 4,096-token maximum |
| Hindsight, Gemini 3 | 97.10 | 96.40 | 80.00 | 87.20 | 94.90 | 91.00 | 91.40 | Not reported; released recall default is a 4,096-token maximum |

Primary sources: [DimMem](https://arxiv.org/html/2605.15759),
[Mnemis](https://arxiv.org/html/2602.15313), and
[Hindsight](https://arxiv.org/html/2512.12818). Estimated token ranges must be
labeled as estimates in the paper and kept separate from directly reported
measurements.

## Additional aggregate or differently grouped results

| Method | Accuracy | Token use | Limitation for the main table |
| --- | ---: | ---: | --- |
| CoM, GPT-4o-mini | 74.20 | 8.2K | Reports broader single-hop, multi-hop, temporal, and knowledge groups rather than all six LongMemEval types |
| CoM, Qwen-32B | 76.40 | 8.8K | Different reader; broader question groups |
| MemRetriever, Gemini 3 Flash backend | 83.60 | 432 retrieved-evidence tokens | Aggregate only; token field describes the compact final evidence pool rather than complete end-to-end API traffic |
| MemRetriever, 4B RL | 81.90 | 662 retrieved-evidence tokens | Aggregate only; learned multi-step retrieval protocol |
| APEX-MEM, Claude 4.5 Sonnet | 86.20 | Not reported | Aggregate only; different reader and up to 40 ReAct tool calls |

Primary sources: [CoM](https://aclanthology.org/2026.acl-long.534.pdf),
[MemRetriever](https://arxiv.org/html/2609.11951), and
[APEX-MEM](https://aclanthology.org/2026.acl-long.749.pdf). CoM's published
end-to-end token accounting includes a different set of costs from RecMem's
query-only table, so their token columns should not be merged without an
explicit accounting label.

## How systems allocate context

| Method family | Allocation behavior | Per-question-type token report? |
| --- | --- | --- |
| Naive RAG, Mem0, RecMem | Mostly fixed top-k retrieval | No |
| LycheeMemory | Planner chooses routes, followed by fixed retrieval counts | No |
| DimMem | Fixed multi-route retrieval with conditional assistant reconstruction | No |
| Mnemis | Hierarchical traversal with branch-level early stopping | No |
| CoM | Fixed candidate pool with score-drop path truncation | No |
| MemRetriever | Search-and-reflect agent explicitly decides when it is done | No |
| Hindsight | Caller chooses retrieval depth and maximum token budget | No |
| APEX-MEM | ReAct retrieval with a maximum call count and agent stopping | No |

Published work generally reports one mean token count. TagGraph should report
the distribution of actual reader prompt tokens overall and by question type,
while keeping its runtime budget decision independent of benchmark type labels.

## TagGraph completed result

The primary inferential result is the frozen 325-query held-out
exact-evidence split: 84.62% answer accuracy (275/325), 89.23% every-gold
top-12 retrieval (290/325), 5,908 mean note-body tokens, and 7,161 mean reader
prompt-plus-completion tokens. The all-500 row in the main table is secondary
and descriptive because it also includes development questions and 21
questions without positive exact-evidence-note labels.

On all 500 questions, TagGraph answers 427 correctly (85.40%). Every question
receives 12 complete notes; the 16,384-token safety ceiling never binds. Mean
reader prompt use is 6,906 tokens and mean completion use is 235 tokens.
Generated tag headings and the evaluation judge are excluded from those token
totals.

The direct paired compatibility comparison holds the current corpus, 324
queries, top-12 ceiling, GPT-4.1-mini reader, prompt, and judge fixed:

| Paired current-corpus metric | Submission-era Stopwords | Experiment 5 | Change |
| --- | ---: | ---: | ---: |
| Every gold note in top 12 | 70.68% | **89.20%** | +18.52 pp |
| Official answer accuracy | 74.69% | **84.57%** | +9.88 pp |
| Mean note-body tokens | 6,008 | **5,909** | -99 |

Experiment 5 wins 42 paired questions and loses 10 (`p = 0.0000091`, exact
two-sided McNemar/binomial test). This comparison isolates the ranking change;
it is not an exact reproduction of the older submitted 499-question run,
which used an older corpus, GPT-4o as reader, and token budgets.

## Historical 31-case token-budget pilot

The pilot below uses an earlier Experiment 5 ordering and is retained only to
show how complete-note context grows with fixed body-token budgets. It must
not replace the completed top-12 row above.

| Budget | Completed cases | Accuracy | Mean context notes | Mean body tokens | Mean reader prompt tokens | Mean total query tokens |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,048 | 31 | 77.42% | 5.87 | 2,032 | 2,557 | 2,812 |
| 4,096 | 31 | 80.65% | 10.23 | 4,079 | 4,920 | 5,182 |
| 8,192 | 31 | 80.65% | 18.55 | 8,176 | 9,616 | 9,893 |
| 12,288 | 31 | **87.10%** | 27.23 | 12,272 | 14,329 | 14,607 |

Mean total query tokens are reader prompt plus reader completion and exclude
the evaluation judge. The pilot manifest is
`reproducibility/longmemeval_s_answer_pilot_v3.txt`, SHA-256
`d37dcbefd9b764306c928a735cba6a0137e23a7b48fd3282dcc96c1401f8cda4`.

| Question type | Cases | 2K | 4K | 8K | 12K |
| --- | ---: | ---: | ---: | ---: | ---: |
| Knowledge update | 4 | 100.0% | 100.0% | 100.0% | 100.0% |
| Multi-session | 9 | 55.6% | 66.7% | 55.6% | 55.6% |
| Single-session assistant | 3 | 100.0% | 100.0% | 100.0% | 100.0% |
| Single-session preference | 3 | 66.7% | 66.7% | 66.7% | 100.0% |
| Single-session user | 4 | 100.0% | 100.0% | 100.0% | 100.0% |
| Temporal reasoning | 8 | 75.0% | 75.0% | 87.5% | 100.0% |

Exploratory post-stratified estimates using the full 490-case question-type
distribution are 79.5%, 82.5%, 82.8%, and 88.1%. Because several subgroup
denominators are very small, use these only to plan the full sweep.

At 12K, every answerable pilot case contains all of its annotated evidence
notes. The four remaining failures are all multi-session cases, so this pilot's
remaining 12K gap is caused by reader synthesis, distracting context, or the
benchmark's expected inference rather than missing annotated evidence.

For every row, record the ingestion model, completed-case denominator, reader,
judge, prompt protocol, temperature, ranking artifact hash, and source-code
commit. The current sweep uses Qwen3-small ingestion, GPT-4.1-mini as reader,
the official GPT-4o binary judge, Chain-of-Note, and temperature zero.

## Interpretation rules

1. Presence of exact evidence is a retrieval metric, not answer accuracy.
2. `@k` comparisons report complete notes; token comparisons report the exact
   reader-visible note bodies and final API prompt tokens.
3. Generated TagGraph headings are retrieval metadata. They are excluded from
   the reader context and from reader-body budget accounting.
4. Ingestion tokens are reported separately as offline construction cost.
5. A fixed top-k result must include its actual token distribution because note
   lengths vary and rare notes are much longer than the median.
