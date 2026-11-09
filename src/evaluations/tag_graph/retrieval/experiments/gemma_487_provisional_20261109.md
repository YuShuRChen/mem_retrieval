# Gemma 487-case provisional rerun: Experiments 1–5

## Scope

This is a provisional rerun on the 487 complete Gemma LongMemEval-S-cleaned
cases available locally on 2026-11-09. The 13 incomplete cases are excluded
before split assignment and from every denominator. The rerun also includes
the complete local ATANT, LoCoMo, and LongMemEval-oracle corpora.

The teammate's NRP recovery is the authoritative source for the remaining 13
Gemma cases. When those cases arrive, replace this result atomically with a
500-case rerun; do not combine it with the discarded local Gemini recovery.

Raw outputs are under:

```text
artifacts/evaluation_results/gemma_487_provisional_20261109/gemma/
```

That directory is intentionally gitignored. This report is the tracked compact
record of the run.

## Experiment 1: source and evidence coverage

S-cleaned contains 466 positive-evidence cases and 21 abstention cases. All
487 complete cases are indexed. For every positive-evidence S-cleaned case,
the exact annotated evidence note is indexed and its evidence text is
preserved both literally and after normalization. LoCoMo and LongMemEval
oracle also reach 100% exact-evidence-note indexing and source-text
preservation for their valid labels.

ATANT uses answer-content markers rather than exact source-note labels. Across
its 1,835 queries, 98.96% match literally and 99.35% match after the benchmark
normalization. Remaining marker mismatches require semantic review and are not
interpreted as missing exact-note labels.

## Experiment 2: query-to-tag matching

The development split selects two operating points because compact retrieval
and completeness have different uses.

| Track | Selected matcher | Threshold | Any gold | Every gold | Gold recall | Notes retained |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Compact / any-gold | Dense full-path | 0.20 | 99.91% | 97.62% | 99.02% | 59.41% |
| Completeness / every-gold | Dense per-level maximum | 0.10 | 100.00% | 99.91% | 99.97% | 90.35% |

These are equal-weight development macros across all four benchmarks, not
S-cleaned-only percentages. The completeness track is carried forward when
the objective is to make every annotated evidence note reachable.

## Experiment 3: tag, body, and 5W recovery

For both objectives, development selection keeps the selected tag matcher
alone. Body and 5W recovery add many notes without enough marginal coverage
to win the predeclared selection rule.

| Track | Selected policy | Any gold | Every gold | Gold recall | Notes retained |
| --- | --- | ---: | ---: | ---: | ---: |
| Compact / any-gold | Tags only | 99.91% | 97.62% | 99.02% | 59.41% |
| Completeness / every-gold | Tags only | 100.00% | 99.91% | 99.97% | 90.35% |

On the compact track, always-on 5W recovery reaches 100% any-gold and 98.87%
every-gold, but retains 89.88% of notes. On the completeness track, it reaches
99.95% every-gold while retaining 97.04% of notes. These are useful ceilings,
not selected filters.

## Experiment 4: graph hierarchy expansion

The selected policy is again no expansion on both tracks. Graph expansion can
recover a small number of missing gold notes, but the broad parent subtrees
retain substantially more distractors.

| Track | Selected | Every gold | Notes retained | Best graph recovery | Graph every gold | Graph notes retained |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| Compact / any-gold | `tags__none` | 97.62% | 59.41% | `tags_facet_le_2__parent_subtree_h2` | 98.62% | 82.29% |
| Completeness / every-gold | `tags__none` | 99.91% | 90.35% | `tags__parent_subtree_h2` | 99.95% | 94.60% |

This is a negative filtering result for broad hierarchy expansion, not a claim
that graph-derived ranking signals cannot help after filtering.

## Experiment 5: rank the final gold note early

The memory-safe 43-condition development sweep selects:

```text
lastgold_combined_n50_max30
```

This combines 50% normalized deterministic evidence score with 50% combined
tag-and-body MiniLM similarity, then applies a 30% maximum-note session prior.
The held-out results are:

| Benchmark | Evaluable | Candidate any | Candidate every | Mean final-gold rank | Median | Every@4 | Every@8 | Every@12 | Every@20 | MRR@20 | All gold at 2K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LoCoMo | 893 | 99.44% | 99.10% | 24.40 | 3 | 60.47% | 71.22% | 75.48% | 80.29% | 0.5716 | 87.23% |
| LongMemEval oracle | 327 | 100.00% | 100.00% | 3.81 | 3 | 74.92% | 91.13% | 96.33% | 99.39% | 0.8034 | 77.98% |
| LongMemEval S-cleaned | 318 | 100.00% | 100.00% | 6.08 | 3 | 67.92% | 83.65% | 90.25% | 94.97% | 0.7757 | 72.96% |
| **Exact-benchmark macro** | **1,538 total** | **99.81%** | **99.70%** | **11.43** | — | **67.77%** | **81.99%** | **87.35%** | **91.55%** | **0.7169** | **79.39%** |

For S-cleaned, every gold note is within 2,048, 4,096, and 8,192 note-body
tokens for 72.96%, 86.16%, and 92.77% of evaluable held-out questions,
respectively. Token accounting excludes generated tag/date headings.

ATANT remains a separate answer-marker diagnostic: its held-out MRR@20 is
0.9270 and Every@8 is 99.69%. It is excluded from the exact-evidence macro
because it does not provide the same exact source-note labels.

## Why this differs slightly from the earlier Gemma table

The earlier paper-facing Gemma table reports 87.43% exact-benchmark macro
Every@12. It uses the separately frozen `filter_recovery_audit.py` universal
standard candidate set, for which every held-out gold note is reachable.

This provisional public-pipeline rerun reports 87.35%. It wires Experiment 5
directly to Experiment 3's completeness-track `tags_gated_facet` export, as
the public Experiments 1–5 runner currently specifies. That export misses some
LoCoMo evidence (99.10% every-gold reachability), producing LoCoMo Every@12
75.48% rather than 75.70%. Oracle and S-cleaned are effectively unchanged.
The difference is therefore candidate-source provenance, not evidence of
Gemma corpus regression.

The universal-filter paper result and this public-pipeline diagnostic must
remain separately labeled until the reviewer runner has one explicitly frozen
candidate-set contract.

## Reproduce this provisional run

The top-level runner now executes Experiment 5 one benchmark per process,
aggregates development, freezes the selected condition, and then evaluates
that condition. This avoids retaining all per-query rows from the ranking
sweep in memory.

```bash
TIKTOKEN_CACHE_DIR=data/model_cache/tiktoken \
.venv/bin/python tools/run_retrieval_paper_experiments.py \
  --experiments 1 2 3 4 5 \
  --ingestion-model gemma \
  --corpus-root data/four_pass_ingestion/relation_hierarchy_v1 \
  --benchmark atant --benchmark locomo \
  --benchmark longmemeval --benchmark longmemeval_s_cleaned \
  --output-root \
  artifacts/evaluation_results/gemma_487_provisional_20261109
```

The semantic model and `o200k_base` tokenizer must already be cached for a
fully offline run, or pass `--allow-download` once. Experiment 5 makes no
answer-model API calls during the ranking command above; downstream answering
is a separate invocation documented below.

## Experiment 5 downstream answering

The 318 held-out exact-evidence S-cleaned questions were answered using the
first 12 complete note bodies from the selected Gemma ordering under a
16,384-token safety ceiling. The reader is GPT-4.1-mini with the LongMemEval
Chain-of-Note prompt and temperature zero. The judge is
`gpt-4o-2024-08-06` with the official binary LongMemEval prompt. The ceiling
never binds: every question receives exactly 12 notes.

```bash
.venv/bin/python -m \
  src.evaluations.tag_graph.retrieval.experiments.answer_ranked \
  --ranking \
  artifacts/evaluation_results/gemma_487_provisional_20261109/gemma/ranking_evaluation_shards/longmemeval_s_cleaned/selected_per_query.csv \
  --ranking-benchmark longmemeval_s_cleaned \
  --evaluation-split evaluation --evaluable-only \
  --dataset benchmark/longmemeval/longmemeval_s_cleaned.json \
  --corpus-root \
  data/four_pass_ingestion/relation_hierarchy_v1/longmemeval/longmemeval_s_cleaned/tag_graph/openai/gemma \
  --output-dir \
  artifacts/evaluation_results/gemma_487_provisional_20261109/gemma/answer_ranked_top12 \
  --token-budget 16384 --max-notes 12
```

| Result | Value |
| --- | ---: |
| Completed held-out questions | 318 |
| Official answer accuracy | **83.96% (267/318)** |
| Any annotated gold note in top 12 | 98.43% (313/318) |
| Every annotated gold note in top 12 | 90.25% (287/318) |
| Mean complete notes | 12.00 |
| Mean note-body tokens | 5,913 |
| Mean reader prompt tokens | 6,924 |
| Mean reader completion tokens | 242 |

| Question type | Cases | Correct | Accuracy |
| --- | ---: | ---: | ---: |
| Knowledge update | 47 | 44 | 93.62% |
| Multi-session | 82 | 59 | 71.95% |
| Single-session assistant | 36 | 35 | 97.22% |
| Single-session preference | 22 | 17 | 77.27% |
| Single-session user | 43 | 42 | 97.67% |
| Temporal reasoning | 88 | 70 | 79.55% |

The retrieval/answer decomposition is:

| Top-12 evidence state | Cases | Correct | Accuracy |
| --- | ---: | ---: | ---: |
| Every annotated gold note present | 287 | 261 | **90.94%** |
| Some, but not every, gold note present | 26 | 5 | 19.23% |
| No annotated gold note present | 5 | 1 | 20.00% |

Thus, 25 of the 51 answer errors occur after the retriever omits at least one
annotated evidence note, while 26 remain reader-side errors despite complete
annotated evidence. Multi-session and temporal reasoning remain the weakest
question types. The provisional Gemma accuracy is 0.66 percentage points below
the 84.62% Qwen held-out result, but this is not a paired comparison: the
complete-case corpora produce 318 versus 325 evaluable held-out questions.

The run completed within the 2026-11-09 UTC complimentary pools. The shared
ledger records 2,278,759 of 2,500,000 small-model tokens and 116,491 of
250,000 large-model tokens, with no active reservation. Raw answer artifacts
are under:

```text
artifacts/evaluation_results/gemma_487_provisional_20261109/
  gemma/answer_ranked_top12/
```

## Hugging Face publication

The complete QA bundle is published immutably on the `evaluation-results`
branch of `TGMR/four_pass_ingestion` at:

```text
relation_hierarchy_v1/experiments/05_ranking/gemma/
  longmemeval_s_cleaned/top12-487-provisional-20261109/
```

Publication commit:
[`2ba02b9106c268c4c5bae60c273c15ba9304e7b0`](https://huggingface.co/datasets/TGMR/four_pass_ingestion/commit/2ba02b9106c268c4c5bae60c273c15ba9304e7b0).
The indexed bundle contains eight result files plus `publication.json`; its
content digest is
`36a7dc5cb9aca7cfcfb3f2c193d27032fc5b8609033283399d9986153fb17884`.
`corpus_equivalence.json` records that the evaluated local tree and promoted
remote `main` tree have identical public note files; only private ingestion
checkpoint files and the directory prefix differ.
