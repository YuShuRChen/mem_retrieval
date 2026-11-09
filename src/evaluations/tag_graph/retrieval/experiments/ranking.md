# Experiment 5: note ranking after universal filtering

> **Status (2026-11-01):** The shared base-ranker search and held-out
> evaluation are complete for Qwen3-small and Gemma. Auxiliary temporal,
> answer-bearing, evidence-set, and graph reranking remain targeted follow-up
> stages rather than part of the result below.

**Runner:** `ranking.py`

**Joint selector:** `joint_ranking_selection.py`

## Question

After the universal note filter fixes the candidate set, which model-agnostic
score places the **final annotated gold note** as early as possible? This is
stricter than first-gold MRR: if a question needs three notes at ranks 1, 2,
and 10, its final-gold rank is 10.

Gold labels are used only for development selection and evaluation. They do
not enter filtering or ranking scores. Questions with malformed or
unresolvable benchmark source IDs are excluded consistently from both stages.

Both ATANT and LoCoMo were run for the Qwen3-small and Gemma ingestion
conditions. LoCoMo is part of the held-out exact-evidence table. ATANT is a
separate answer-marker diagnostic and is excluded from the exact-evidence
macro. The corrected Qwen ATANT held-out artifact predates the shared final
base and uses `lastgold_combined_n50_max40`; the 2026-11-09 Gemma diagnostic
uses `lastgold_combined_n50_max30`. This distinction is recorded so the mere
existence of an ATANT run is not confused with inclusion in the final macro.

## Fixed input

The run consumes `candidate_sets.csv` from `filter_recovery_audit.py` using
policy `standard`. The policy combines lexical tag matches, per-level dense
tag matches, a zero-evidence 5W fallback, and a bounded dense note-body fringe.
Ranking never reconstructs sessions or silently expands the candidate set.

The primary run uses the standard filter rather than the descriptive
conservative-recovery fallback. On the held-out partitions used below, every
gold note survives the standard filter for both ingestion models.

## Base ranking sweep

The reproducible `core-base` profile contains 43 conditions:

- the default deterministic score and five deterministic group ablations;
- tag-only, combined tag-and-body, 75/25 separate tag/body, and 50/50 separate
  tag/body embeddings;
- neural weights of 30%, 50%, and 70%; and
- direct note ranking, a 30% maximum-note session prior, or a 30% top-three-
  mean session prior.

Every note is embedded independently with
`sentence-transformers/all-MiniLM-L6-v2`. This avoids the session-prefix
truncation problem in the historical session-ranking diagnostic.

Both ingestion models independently select the same condition, and the joint
worst-model-first selector confirms it:

```text
lastgold_combined_n50_max30
```

Its score is:

```text
deterministic(note) = 25% lexical + 25% tag + 50% structured

base(note) = 50% normalized deterministic(note)
           + 50% normalized embedding(query, "Tags: ...\nNote: ...")

session(session_id) = max(base(note) for notes in that session)

final(note) = 70% base(note) + 30% session(note.session_id)
```

The structured deterministic group includes auditable entity, date, concept-
proximity, status, and supersession signals. The selected base does not add a
direct recency, answer-bearing, duplicate, or graph bonus.

## Held-out result

`Every@k` means every exact annotated gold note occurs among the first `k`
ranked notes. MRR@20 measures only the first gold note and is therefore a
secondary metric. `All gold at 2K` uses complete note bodies packed under
2,048 `o200k_base` tokens.

### Qwen3-small ingestion

| Benchmark | Evaluable | Reachable | Mean final-gold rank | Median | Every@4 | Every@8 | Every@12 | Every@20 | MRR@20 | All gold at 2K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LoCoMo | 893 | 100.00% | 29.00 | 3 | 59.91% | 69.99% | 75.36% | 79.51% | 0.5441 | 86.45% |
| LongMemEval oracle | 327 | 100.00% | 4.10 | 3 | 72.78% | 91.13% | 95.41% | 98.47% | 0.7864 | 76.76% |
| LongMemEval S-cleaned | 325 | 100.00% | 7.01 | 3 | 63.38% | 83.08% | 89.23% | 92.62% | 0.7741 | 68.92% |
| **Exact-benchmark macro** | **1,545 total** | **100.00%** | **13.37** | — | **65.36%** | **81.40%** | **86.67%** | **90.20%** | **0.7015** | **77.38%** |

### Gemma ingestion

| Benchmark | Evaluable | Reachable | Mean final-gold rank | Median | Every@4 | Every@8 | Every@12 | Every@20 | MRR@20 | All gold at 2K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LoCoMo | 893 | 100.00% | 25.98 | 3 | 60.58% | 71.22% | 75.70% | 80.40% | 0.5707 | 87.68% |
| LongMemEval oracle | 327 | 100.00% | 3.80 | 3 | 75.23% | 91.13% | 96.33% | 99.39% | 0.8034 | 78.29% |
| LongMemEval S-cleaned | 318 | 100.00% | 6.06 | 3 | 67.61% | 83.96% | 90.25% | 94.97% | 0.7780 | 72.96% |
| **Exact-benchmark macro** | **1,538 total** | **100.00%** | **11.95** | — | **67.81%** | **82.10%** | **87.43%** | **91.59%** | **0.7173** | **79.64%** |

Macro rows give each benchmark equal weight; the displayed total is the sum
of evaluable questions, not the macro denominator. Gemma has fewer evaluable
S-cleaned questions because incomplete or unresolvable cases are not counted.
For Qwen3-small, the completion policy now recognizes an audited
`success_empty` source exclusion in `505af2f5`; the corpus therefore has 500
complete cases and 325 exact-evidence questions in the held-out split.

### Provisional direct Experiment 3 → Experiment 5 rerun

A 2026-11-09 rerun on the 487 currently complete Gemma S-cleaned cases wires
Experiment 5 directly to Experiment 3's completeness-track
`tags_gated_facet` export. S-cleaned remains at 90.25% Every@12, with 100%
held-out any- and every-gold candidate reachability. The exact-benchmark macro
is 87.35%, slightly below the 87.43% universal-standard result above because
the Experiment 3 export retains every LoCoMo gold note for 99.10% rather than
100% of evaluable questions. See
[`gemma_487_provisional_20261109.md`](gemma_487_provisional_20261109.md) for
the full table and provenance. The two results are intentionally kept
separate rather than silently mixing candidate-set contracts.

Downstream answering on all 318 exact-evidence held-out questions from this
487-case snapshot reaches **83.96%** official accuracy (267/318) with the first
12 complete notes. Every annotated gold note is present for 90.25% (287/318);
conditioned on that complete evidence, answer accuracy is 90.94% (261/287).
See [`answer_ranked.md`](answer_ranked.md) for token use and question types.

## Qwen downstream answering

The frozen Qwen ordering is evaluated with 12 complete note bodies under a
16,384-token safety ceiling, GPT-4.1-mini with the LongMemEval Chain-of-Note
prompt, temperature zero, and the official GPT-4o binary judge. The ceiling
never binds.

| Population | Answer accuracy | Every gold note in top 12 | Mean note-body tokens | Mean reader total tokens |
| --- | ---: | ---: | ---: | ---: |
| Held-out exact-evidence questions | **84.62%** (275/325) | 89.23% (290/325) | 5,908 | 7,161 |
| All S-Cleaned questions, descriptive | **85.40%** (427/500) | 90.19% (432/479 positive-evidence questions) | 5,897 | 7,141 |

The all-500 every-gold denominator is 479 because 21 benchmark questions have
no positive exact-evidence-note label. On the 290 held-out questions where
all gold notes are present, answer accuracy is 92.76%; 29 of the 50 held-out
errors omit at least one gold note, while 21 remain reader-side errors despite
complete annotated evidence. See [`answer_ranked.md`](answer_ranked.md) for
question-type results, token accounting, and the paired submission-era
comparison.

On the same 324-query current-corpus subset, the current ranker improves over
the submission-era Stopwords algorithm from 70.68% to 89.20% every-gold
top-12 retrieval and from 74.69% to 84.57% answer accuracy. The reader, judge,
query set, note ceiling, and corpus are held fixed; this is an algorithm
ablation, not an exact reconstruction of the older submitted result.

## What remains difficult

The median final-gold rank is 3 on every benchmark and ingestion model, but
the mean exposes a long multi-note tail.

| Benchmark / subset | Qwen Every@12 | Gemma Every@12 | Qwen mean final-gold rank | Gemma mean final-gold rank |
| --- | ---: | ---: | ---: | ---: |
| LoCoMo, one gold note | 87.34% | 86.91% | 11.33 | 11.54 |
| LoCoMo, multiple gold notes | 31.05% | 34.21% | 94.37 | 79.44 |
| Oracle, multiple gold notes | 92.42% | 93.94% | 5.63 | 5.22 |
| S-cleaned, multiple gold notes | 85.78% | 86.93% | 8.46 | 7.28 |

LoCoMo types 1 and 3 are the weakest groups. Several worst cases combine
broad questions with annotations spread over many repeated topics, and some
annotations point to acknowledgements or questionable evidence turns. The
benchmark labels are retained exactly; the report does not silently relabel
them.

For LongMemEval, the remaining failures are more actionable. Multi-session
questions are weakest, followed by temporal and preference questions in
S-cleaned. These motivate the next targeted sweep:

1. answer-bearing and temporal weights around the shared base;
2. complementary-evidence and duplicate/repeated-session reranking over the
   first 24 notes; and
3. graph-specific ranking signals in the deferred Experiment 6 follow-up.

## How to reproduce

Run the development sweep for each ingestion model:

```bash
TIKTOKEN_CACHE_DIR=data/model_cache/tiktoken \
.venv/bin/python -m \
  src.evaluations.tag_graph.retrieval.experiments.ranking \
  --phase last-gold-weight-search \
  --search-profile core-base \
  --benchmark locomo --benchmark longmemeval \
  --benchmark longmemeval_s_cleaned \
  --ingestion-model qwen3-small \
  --corpus-root data/four_pass_ingestion/relation_hierarchy_v1 \
  --filter-candidates \
  artifacts/evaluation_results/reviewer_full/qwen3-small/filter_recovery_audit/candidate_sets.csv \
  --filter-policy standard \
  --evaluation-split development --summary-only \
  --output-dir \
  artifacts/evaluation_results/reviewer_full/qwen3-small/ranking_universal_standard_development
```

Repeat with `gemma` and its candidate/output paths. Select one shared
condition:

```bash
.venv/bin/python -m \
  src.evaluations.tag_graph.retrieval.experiments.joint_ranking_selection \
  --selection qwen3-small=artifacts/evaluation_results/reviewer_full/qwen3-small/ranking_universal_standard_development/development_selection.csv \
  --selection gemma=artifacts/evaluation_results/reviewer_full/gemma/ranking_universal_standard_development/development_selection.csv \
  --output-dir \
  artifacts/evaluation_results/reviewer_full/joint_ranking_universal_standard_development
```

Evaluate the selected condition once on held-out queries by replacing
`--search-profile core-base --evaluation-split development --summary-only`
with:

```text
--condition lastgold_combined_n50_max30 --evaluation-split evaluation
```

The evaluation output keeps `selected_per_query.csv`, including complete
ranked note IDs, exact gold IDs, final-gold rank, fixed-cutoff metrics, token-
budget coverage, and timing. The run is offline after the MiniLM and tokenizer
caches have been populated; it makes no answer-model API calls.

## Implementation and verification notes

- Ranking implementation lives under `src/methods/tag_graph/retrieval/`;
  experiment orchestration and selection live under
  `src/evaluations/tag_graph/retrieval/experiments/`.
- BM25 document frequencies are precomputed once per case. Earlier code
  rescanned the full case for every candidate/query pair, which changed only
  runtime, not the formula.
- Deterministic scores are computed and normalized over the filtered candidate
  pool, matching the two-phase filter-then-rank design.
- The exhaustive 437-condition builder remains available with
  `--search-profile full`; it is not the current paper selection run.
- The top-level reviewer runner executes the 43-condition paper sweep one
  benchmark per process, aggregates development, freezes the winner, and then
  runs held-out evaluation. This bounds peak memory without changing the
  ranking conditions.
- The current method/ranking tests pass: 115 tests across the ranking and
  TagGraph retrieval suites.
