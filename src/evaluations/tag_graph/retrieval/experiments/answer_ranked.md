# Experiment 5 downstream answering

## Question

Given the frozen Experiment 5 note ordering, how do answer accuracy, evidence
volume, and API token use change as the reader receives either a fixed number
of complete notes or a fixed body-token budget?

This is the downstream portion of Experiment 5. It does not select a new
ranker and does not use answer judgments to change retrieval weights.
It is intentionally restricted to LongMemEval-S-cleaned: ATANT and LoCoMo are
evaluated through their source/filter/ranking metrics and are not sent through
this LongMemEval-specific reader/judge protocol.

## Frozen protocol

- Benchmark: LongMemEval-S-cleaned.
- Ingestion condition: Qwen3-small four-pass-v6 role-aware notes.
- Ranking: frozen
  `ranking_universal_standard_full500_all_queries/selected_per_query.csv`
  ordering for the current top-12 result. The earlier token-budget pilot used
  the historical `ranking_exact_evidence/selected_per_query.csv` ordering.
- Reader: GPT-4.1-mini, LongMemEval Chain-of-Note prompt, temperature zero.
- Judge: `gpt-4o-2024-08-06`, official binary LongMemEval prompt.
- Budgets: 2,048, 4,096, 8,192, and 12,288 reader-visible body tokens.
- Tokenizer: `o200k_base` for conservative local context accounting; API usage
  fields provide the authoritative final prompt and completion counts.

Generated TagGraph heading tags are retrieval metadata. The reader prompt
removes them, so they are also excluded from the context budget. The packer
admits complete notes only. If a note does not fit the remaining budget, it is
skipped and later shorter notes may still be admitted. `--max-notes` can apply
a top-k ceiling in addition to the hard token limit.

## Daily complimentary-token guard

Before making a request, the runner estimates the full configured reader and
judge output allowances, reserves both complimentary pools in
`artifacts/evaluation_results/api_usage/openai_daily_tokens.json`, and refuses
the batch if either pool could cross its UTC daily limit. Completed responses
are cached and actual API-reported tokens are deduplicated into the ledger.
Interrupted runs resume without repeating cached calls.

Because the estimate is deliberately conservative, run paired incremental
limits across budgets rather than launching four complete sweeps at once. Stop
when the next paired batch fails preflight.

## Run

Example for the 4K condition:

```bash
.venv/bin/python -m \
  src.evaluations.tag_graph.retrieval.experiments.answer_ranked \
  --ranking artifacts/evaluation_results/reviewer_full/qwen3-small/ranking_exact_evidence/selected_per_query.csv \
  --ranking-benchmark longmemeval_s_cleaned \
  --corpus-root data/four_pass_ingestion/relation_hierarchy_v1/longmemeval/longmemeval_s_cleaned/tag_graph/openai/qwen3-small \
  --output-dir artifacts/evaluation_results/reviewer_full/qwen3-small/ranking_exact_evidence/answering_body_whole_4096 \
  --token-budget 4096 \
  --limit 25
```

Add `--budget-check-only` to write the preflight without making API calls.
Increase `--limit` to resume the same ordered prefix. Do not change the output
directory for a resumed condition because its append-only response cache is
part of the reproducibility record.

Limited runs default to `--sample-order stable-hash`, a deterministic order
over the whole benchmark. This avoids the source CSV's question-type blocks.
Use `--sample-order source` only to reproduce the earlier source-prefix pilot.
For the frozen paper pilot, use
`--case-id-file reproducibility/longmemeval_s_answer_pilot_v3.txt`. The output
records its path and SHA-256 hash. The manifest contains 31 cases: 4 KU, 9 MS,
3 SSA, 3 SSP, 4 SSU, and 8 TR. Its SHA-256 is
`d37dcbefd9b764306c928a735cba6a0137e23a7b48fd3282dcc96c1401f8cda4`.

## Outputs

- `responses.jsonl`: append-only reader and judge cache.
- `per_query.csv`: answers, judgments, selected note IDs, and actual tokens.
- `question_type_summary.csv`: accuracy and context use by question type.
- `summary.json` and `summary.md`: aggregate accuracy and token statistics.
- `token_budget_preflight.json`: reservation estimate and remaining allowance.

## Completed LongMemEval-oracle top-12 evaluation

LongMemEval oracle contains only the benchmark-provided evidence sessions, so
this condition isolates note ordering and reader synthesis. It does **not**
measure rejection of irrelevant sessions. The evaluation uses the held-out 327
exact-evidence questions, the same reader and judge as S-cleaned, and the first
12 complete note bodies under a 16,384-token safety ceiling.

```bash
.venv/bin/python -m \
  src.evaluations.tag_graph.retrieval.experiments.answer_ranked \
  --ranking artifacts/evaluation_results/reviewer_full/qwen3-small/ranking_universal_standard_evaluation/selected_per_query.csv \
  --ranking-benchmark longmemeval \
  --evaluation-split evaluation \
  --evaluable-only \
  --dataset benchmark/longmemeval/longmemeval_oracle.json \
  --corpus-root data/four_pass_ingestion/relation_hierarchy_v1/longmemeval/longmemeval_oracle/tag_graph/openai/qwen3-small \
  --output-dir artifacts/evaluation_results/reviewer_full/qwen3-small/answer_ranked_oracle_top12 \
  --token-budget 16384 \
  --max-notes 12
```

| Result | Qwen3-small |
| --- | ---: |
| Held-out exact-evidence questions | 327 |
| Official answer accuracy | **90.83% (297/327)** |
| Any annotated gold note in top 12 | **100.00% (327/327)** |
| Every annotated gold note in top 12 | 95.41% (312/327) |
| Mean complete notes | 9.33 |
| Mean note-body tokens | 4,705 |
| Mean reader prompt tokens | 5,533 |
| Mean reader completion tokens | 221 |

| Question type | Cases | Correct | Accuracy |
| --- | ---: | ---: | ---: |
| Knowledge update | 48 | 46 | 95.83% |
| Multi-session | 85 | 75 | 88.24% |
| Single-session assistant | 38 | 37 | 97.37% |
| Single-session preference | 26 | 16 | 61.54% |
| Single-session user | 42 | 42 | **100.00%** |
| Temporal reasoning | 88 | 81 | 92.05% |

When every annotated gold note is in the top 12, 290/312 questions are
answered correctly (92.95%). When only part of the gold set is present, 7/15
are correct (46.67%). No oracle query lacks all gold evidence. The largest
remaining weakness is single-session preference reasoning, not retrieval
coverage.

The complete Qwen artifact is
`artifacts/evaluation_results/reviewer_full/qwen3-small/answer_ranked_oracle_top12/`.

### Gemma paired diagnostic

The same protocol has completed a deterministic 97-question stable-hash
prefix for Gemma. It is a progress diagnostic, not a paper result: 230 of 327
questions remain. Gemma is 89/97 (91.75%) and Qwen is 90/97 (92.78%) on the
same questions. Gemma has any gold in the top 12 for 97/97 and every gold for
92/97. Resume the same output directory with `--limit 327` after the next UTC
budget reset; cached calls will not be repeated.

The 2026-11-10 UTC calls used 2,413,649 small-pool tokens and 144,994
large-pool tokens in total across the complete Qwen run and Gemma prefix. A
ledger identity bug initially undercounted separately billed identical prompts
across output directories; response-cache reconciliation confirmed both true
totals remained below the complimentary limits. The runner now assigns a
unique usage identity to each actual API response while still deduplicating
copied or seeded cache records.

## Completed held-out top-12 evaluation

The current fixed-count evaluation uses the 325 held-out, exact-evidence
Qwen3-small LongMemEval-S-cleaned queries in the frozen ranking export. It
sends the first 12 complete note bodies under a 16,384-token safety ceiling.
The ceiling never binds: every query receives exactly 12 notes.

```bash
.venv/bin/python -m \
  src.evaluations.tag_graph.retrieval.experiments.answer_ranked \
  --ranking artifacts/evaluation_results/reviewer_full/qwen3-small/ranking_universal_standard_full500_all_queries/selected_per_query.csv \
  --ranking-benchmark longmemeval_s_cleaned \
  --evaluation-split evaluation \
  --evaluable-only \
  --dataset benchmark/longmemeval/longmemeval_s_cleaned.json \
  --corpus-root data/four_pass_ingestion/relation_hierarchy_v1/longmemeval/longmemeval_s_cleaned/tag_graph/openai/qwen3-small \
  --output-dir artifacts/evaluation_results/reviewer_full/qwen3-small/answer_ranked_top12 \
  --token-budget 16384 \
  --max-notes 12
```

| Result | Value |
| --- | ---: |
| Completed held-out queries | 325 |
| Official answer accuracy | **84.62%** (275/325) |
| Any annotated gold note in top 12 | 98.15% (319/325) |
| Every annotated gold note in top 12 | 89.23% (290/325) |
| Mean complete notes | 12.00 |
| Mean note-body tokens | 5,908 |
| Mean reader prompt tokens | 6,920 |
| Mean reader completion tokens | 241 |

| Question type | Cases | Every gold in top 12 | Answer accuracy |
| --- | ---: | ---: | ---: |
| Knowledge update | 47 | 100.0% | 93.6% |
| Multi-session | 84 | 77.4% | 73.8% |
| Single-session assistant | 37 | 100.0% | 97.3% |
| Single-session preference | 23 | 87.0% | 69.6% |
| Single-session user | 43 | 100.0% | 97.7% |
| Temporal reasoning | 91 | 85.7% | 82.4% |

The evidence/answer decomposition makes the current gap concrete:

| Top-12 evidence state | Cases | Correct | Accuracy |
| --- | ---: | ---: | ---: |
| Every annotated gold note present | 290 | 269 | **92.76%** |
| Some, but not every, gold note present | 29 | 5 | 17.24% |
| No annotated gold note present | 6 | 1 | 16.67% |

Thus, improving the last-gold rank is the primary next step: 29 of the 50
wrong answers omit at least one annotated gold note. The remaining 21 errors
occur despite complete annotated evidence. Preference questions are the
clearest reader-side weakness: even conditioned on complete evidence, their
accuracy is 75.00%. Multi-session and temporal questions become 90.77% and
93.59% accurate, respectively, when all gold notes are present.

The restored case `505af2f5` has its single gold note at rank 11 and the
reader answers it correctly. Its 253rd normalized interaction is an audited
synthetic no-response fragment that intentionally produces no note; the
completion fix changes the denominator without inventing content.

The complete artifacts are in
`artifacts/evaluation_results/reviewer_full/qwen3-small/answer_ranked_top12/`.
The shared UTC ledger records 2,320,269 small-pool tokens and 118,435
large-pool tokens for this completed run day, below both complimentary limits.

## Provisional Gemma 487-case held-out top-12 evaluation

The same reader, judge, prompt, temperature, top-12 ceiling, and 16,384-token
safety ceiling were applied to the 318 exact-evidence held-out questions from
the 487 currently complete Gemma S-cleaned cases. The selected Gemma ranker is
`lastgold_combined_n50_max30` from the direct Experiment 3 candidate pipeline.

| Result | Value |
| --- | ---: |
| Completed held-out queries | 318 |
| Official answer accuracy | **83.96% (267/318)** |
| Any annotated gold note in top 12 | 98.43% (313/318) |
| Every annotated gold note in top 12 | 90.25% (287/318) |
| Mean complete notes | 12.00 |
| Mean note-body tokens | 5,913 |
| Mean reader prompt tokens | 6,924 |
| Mean reader completion tokens | 242 |

| Question type | Cases | Answer accuracy |
| --- | ---: | ---: |
| Knowledge update | 47 | 93.62% |
| Multi-session | 82 | 71.95% |
| Single-session assistant | 36 | 97.22% |
| Single-session preference | 22 | 77.27% |
| Single-session user | 43 | 97.67% |
| Temporal reasoning | 88 | 79.55% |

When every annotated gold note is present, 261/287 answers are correct
(90.94%). When only part of the gold set is present, 5/26 are correct
(19.23%); when no gold note is present, 1/5 is correct (20.00%). Therefore 25
of 51 errors omit annotated evidence and 26 remain reader-side errors despite
complete annotated evidence.

The raw artifact is
`artifacts/evaluation_results/gemma_487_provisional_20261109/gemma/answer_ranked_top12/`.
It used 2,278,759 small-pool and 116,491 large-pool tokens on 2026-11-09 UTC,
below the 2.5M and 250K complimentary limits. This result is provisional until
the teammate's NRP run supplies the remaining 13 Gemma cases.

The complete response/judge cache and summaries are published on the Hugging
Face `evaluation-results` branch at
`relation_hierarchy_v1/experiments/05_ranking/gemma/longmemeval_s_cleaned/top12-487-provisional-20261109/`,
commit
[`2ba02b9106c268c4c5bae60c273c15ba9304e7b0`](https://huggingface.co/datasets/TGMR/four_pass_ingestion/commit/2ba02b9106c268c4c5bae60c273c15ba9304e7b0).

## Completed all-500 descriptive evaluation

For completeness, the same frozen ranker, top-12 note ceiling, prompts, reader,
and judge were evaluated over all 500 S-cleaned questions. This is a secondary
descriptive result: it contains both development and held-out cases, and 21
questions do not have positive exact-evidence-note labels. The 325-query result
above remains the primary held-out result.

The runner copies the existing 325-query response cache into a separate,
self-contained artifact. Exact prompt-key matching reuses 650 reader/judge
responses and only the 175 missing reader/judge pairs call the API.

```bash
.venv/bin/python -m \
  src.evaluations.tag_graph.retrieval.experiments.answer_ranked \
  --ranking artifacts/evaluation_results/reviewer_full/qwen3-small/ranking_universal_standard_full500_all_queries/selected_per_query.csv \
  --ranking-benchmark longmemeval_s_cleaned \
  --dataset benchmark/longmemeval/longmemeval_s_cleaned.json \
  --corpus-root data/four_pass_ingestion/relation_hierarchy_v1/longmemeval/longmemeval_s_cleaned/tag_graph/openai/qwen3-small \
  --output-dir artifacts/evaluation_results/reviewer_full/qwen3-small/answer_ranked_top12_all500 \
  --token-budget 16384 \
  --max-notes 12 \
  --sample-order source \
  --seed-response-cache artifacts/evaluation_results/reviewer_full/qwen3-small/answer_ranked_top12/responses.jsonl
```

| Population | Cases | Correct | Accuracy |
| --- | ---: | ---: | ---: |
| All benchmark questions | 500 | 427 | **85.40%** |
| Exact-evidence-labeled questions | 479 | 409 | 85.39% |
| Abstention/no-positive-label questions | 21 | 18 | 85.71% |
| Held-out exact-evidence questions | 325 | 275 | **84.62%** |
| Development exact-evidence questions | 154 | 134 | 87.01% |

| Question type | Cases | Accuracy |
| --- | ---: | ---: |
| Knowledge update | 78 | 94.87% |
| Multi-session | 133 | 73.68% |
| Single-session assistant | 56 | 98.21% |
| Single-session preference | 30 | 73.33% |
| Single-session user | 70 | 98.57% |
| Temporal reasoning | 133 | 81.95% |

Across the 479 exact-evidence-labeled questions, every gold note is in the top
12 for 432 cases; 400 are answered correctly (**92.59%**). Only part of the
gold set is present for 41 cases, of which 8 are correct (19.51%); no gold note
is present for 6 cases, of which 1 is correct (16.67%). This reproduces the
held-out diagnosis on the full corpus: last-gold rank, especially for
multi-session questions, remains the dominant downstream bottleneck.

The 175 new pairs used 1,242,910 small-pool tokens and 60,502 large-pool tokens.
The all-500 artifact is
`artifacts/evaluation_results/reviewer_full/qwen3-small/answer_ranked_top12_all500/`.

## Paired comparison with the submission-era Stopwords ranker

To determine whether the current result is actually better than the ranker
used for the submission diagnostic, we reran the old TagGraph-Stopwords
algorithm over the **current** Qwen3-small corpus and the original 324 held-out
queries. This paired compatibility artifact predates the completion-policy
correction and is retained unchanged. It is a controlled ranking-method
ablation over that common subset: the corpus, queries,
top-12 ceiling, reader, prompt, and judge are held fixed. It is not an exact
reproduction of the submitted 499-question result, which used an older corpus,
GPT-4o as its reader, and token budgets rather than a fixed note count.

The compatibility runner applies the localized graph traversal without TF-IDF:
query terms occurring in more than 15% of a case's notes are removed before
tag matching, nearby graph relations are expanded, and plain lexical overlap
and recency contribute to the final score.

```bash
.venv/bin/python -m \
  src.evaluations.tag_graph.retrieval.experiments.submission_stopwords_ranking \
  --query-manifest artifacts/evaluation_results/reviewer_full/qwen3-small/answer_ranked_top12/per_query.csv \
  --output artifacts/evaluation_results/reviewer_full/qwen3-small/submission_stopwords_ranking_top12/per_query.csv \
  --workers 8
```

Retrieval changed substantially on all 324 paired queries:

| Top-12 metric | Submission-era Stopwords | Current Experiment 5 | Change |
| --- | ---: | ---: | ---: |
| First-gold MRR@12 | 0.5310 | **0.7760** | +0.2451 |
| Any gold note | 91.05% (295/324) | **98.15% (318/324)** | +7.10 pp |
| Every gold note | 70.68% (229/324) | **89.20% (289/324)** | +18.52 pp |

The conservative preflight initially admitted 250 queries. Because actual
reader completions were much shorter than their reserved maximum, a cached
resume safely completed the remaining 74 without exceeding either daily
complimentary pool:

```bash
.venv/bin/python -m \
  src.evaluations.tag_graph.retrieval.experiments.answer_ranked \
  --ranking artifacts/evaluation_results/reviewer_full/qwen3-small/submission_stopwords_ranking_top12/per_query.csv \
  --ranking-benchmark longmemeval_s_cleaned \
  --corpus-root data/four_pass_ingestion/relation_hierarchy_v1/longmemeval/longmemeval_s_cleaned/tag_graph/openai/qwen3-small \
  --output-dir artifacts/evaluation_results/reviewer_full/qwen3-small/answer_submission_stopwords_top12 \
  --token-budget 16384 \
  --max-notes 12 \
  --sample-order source \
  --limit 324
```

| Paired answer result | Submission-era Stopwords | Current Experiment 5 |
| --- | ---: | ---: |
| Official accuracy | 74.69% (242/324) | **84.57% (274/324)** |
| Every gold note in top 12 | 70.68% (229/324) | **89.20% (289/324)** |
| Accuracy when every gold note is present | 93.45% (214/229) | 92.73% (268/289) |
| Mean complete notes | 11.82 | 12.00 |
| Mean note-body tokens | 6,008 | **5,909** |

The current ranker wins 42 paired questions that Stopwords misses; Stopwords
wins 10 that the current ranker misses; 232 are correct under both and 40 are
wrong under both. The 9.88-point paired gain is significant under an exact
two-sided McNemar/binomial test (`p = 0.0000091`). Accuracy conditioned on complete
evidence is essentially unchanged. The downstream improvement therefore comes
primarily from placing every required evidence note inside the first 12, not
from giving the reader more text or changing the reader itself.

The gain is largest on multi-session questions (56.0% to 73.8%) and temporal
reasoning (69.2% to 82.4%). The raw compatibility ranking is in
`artifacts/evaluation_results/reviewer_full/qwen3-small/submission_stopwords_ranking_top12/`;
reader and judge artifacts are in
`artifacts/evaluation_results/reviewer_full/qwen3-small/answer_submission_stopwords_top12/`.

## Historical 31-case token-budget pilot

| Budget | Cases | Accuracy | Mean complete notes | Mean body tokens | Mean reader prompt tokens | Mean reader completion tokens | Reader total |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,048 | 31 | 77.42% | 5.87 | 2,032 | 2,557 | 255 | 2,812 |
| 4,096 | 31 | 80.65% | 10.23 | 4,079 | 4,920 | 262 | 5,182 |
| 8,192 | 31 | 80.65% | 18.55 | 8,176 | 9,616 | 277 | 9,893 |
| 12,288 | 31 | **87.10%** | 27.23 | 12,272 | 14,329 | 277 | 14,607 |

`Reader total` is reader prompt plus reader completion. It excludes the
evaluation judge, making it the closest comparison with published query-time
token counts.

| Question type | Cases | 2K | 4K | 8K | 12K |
| --- | ---: | ---: | ---: | ---: | ---: |
| Knowledge update | 4 | 100.0% | 100.0% | 100.0% | 100.0% |
| Multi-session | 9 | 55.6% | 66.7% | 55.6% | 55.6% |
| Single-session assistant | 3 | 100.0% | 100.0% | 100.0% | 100.0% |
| Single-session preference | 3 | 66.7% | 66.7% | 66.7% | 100.0% |
| Single-session user | 4 | 100.0% | 100.0% | 100.0% | 100.0% |
| Temporal reasoning | 8 | 75.0% | 75.0% | 87.5% | 100.0% |

The raw pilot overrepresents preference questions slightly. Reweighting the
six pilot category accuracies to the complete 490-case question-type
distribution gives exploratory estimates of 79.5%, 82.5%, 82.8%, and 88.1%
at 2K, 4K, 8K, and 12K. These are projections from small subgroups, not final
full-benchmark results.

This pilot uses the earlier Experiment 5 coverage selection. The revised
Experiment 5 Qwen sweep retains both that **coverage** operating point and a
development-selected **minimum-excess** operating point that directly
minimizes non-gold notes before the final gold note. Both will be answered at
fixed ceilings of 4, 8, 12, 16, 20, and 24 complete notes. Comparing those
rows with the token-budget rows will show whether fewer, better ordered notes reduce distractors without losing required
evidence.

The 12K context resolves every sampled preference and temporal question. Its
four remaining failures are all multi-session questions. Every answerable
pilot case has all of its annotated evidence notes in the 12K context, including
those four failures. Their remaining errors come from evidence synthesis,
distracting context, or benchmark interpretation rather than annotated-evidence
omission. More context alone therefore does not close the current multi-session
reader gap.

The four 12K failures are:

| Case | Question | Gold | Reader behavior |
| --- | --- | --- | --- |
| `a08a253f` | Fitness-class days per week | 4 | Counted Tuesday, Thursday, and Saturday and answered 3. |
| `09ba9854_abs` | Bus savings versus taxi | Unanswerable because the user's bus cost is absent | Used generic retrieved Tokyo fare estimates and produced a savings range. |
| `c4a1ceb8` | Distinct citrus fruits used in cocktail recipes | 3 | Counted grapefruit references outside the benchmark's intended recipe set and answered 4. |
| `51c32626` | Sentiment-paper submission date | February 1 | Found the February 1 ACL deadline but declined to infer that it was the submission date. |

This failure set suggests two concrete follow-ups: train or prompt the reader to
prefer user-specific evidence over general advice, and reduce redundant or
off-scope notes once the required evidence set is covered.

The UTC-day ledger stopped with 2,490,981 of 2,500,000 small-model tokens and
220,560 of 250,000 large-model tokens recorded. The remaining 9,019 small
tokens cannot fund another case at all four budgets under the conservative
preflight, so the paired sweep stops at 31 cases without crossing either
complimentary limit.

Also report the same measurements for SSU, SSA, SSP, multi-session, knowledge
update, and temporal-reasoning questions. Runtime budget selection must not use
those benchmark labels; they are analysis groups only.

The cross-method paper table is
[`paper/TAGGRAPH_NAACL_2027/METHOD_COMPARISON.md`](../../../../../paper/TAGGRAPH_NAACL_2027/METHOD_COMPARISON.md).
