# Experiment 3: tag and note-text candidate fusion

> **Result status:** Complete two-track direct-note result for Qwen3-small and
> Gemma. Historical session-expanded results remain below for provenance and
> are explicitly marked superseded.

> **Reporting scope:** The main held-out tables preserve the original
> four-benchmark selection with 490 complete Qwen S-Cleaned cases. The
> full-500 Qwen S-Cleaned confirmation at the end is newer, but it reselects
> within one benchmark and therefore remains a labeled confirmation rather
> than replacing the cross-benchmark result.

> **Newer provisional Gemma rerun (2026-11-09):** The 487-case Experiment 3
> result is recorded in
> [`gemma_487_provisional_20261109.md`](gemma_487_provisional_20261109.md).
> Tags alone remain selected on both development objectives.

Report date: 2026-10-13

**Paired runner:** `tag_text_fusion.py`

## What this experiment tests

Experiment 2 established lexical, embedding-only, and union tag channels and
now preserves two development-selected tag filters. Experiment 3 runs both:

- **answerability first:** the compact `dense_full_path` configuration selected
  by near-best any-evidence coverage;
- **completeness first:** the broader `dense_level_max` configuration selected
  by near-best every-evidence coverage.

Each track retains the three tag channels as ablations and tests whether
note-body words and the hierarchy's 5W facets recover evidence that tags still
miss before ranking. Each track produces its own selected condition, coverage,
and candidate-size values.

The staged pipeline is:

```text
lexical tags
embedding tags
selected dense tags
    -> add note-body matches
    -> conditionally add matching who/what/when/where/why facets
```

The answerability-first thresholds are 0.15 for Qwen3-small and 0.20 for Gemma;
the completeness-first thresholds are 0.15 and 0.10. The body channel uses morphological content-word overlap
against note text with the generated tag header removed. Its primary setting
requires one shared query term. The 5W channel infers an explicit question
facet and can run only when the preceding tag-plus-body stage has no, one, or
two candidates, or unconditionally as a coverage ceiling.

No final ranking occurs here. Candidate provenance is retained so later
ranking can distinguish tag, body-only, and facet-only candidates.

## How to run it

Run Experiments 2 and 3 together so Experiment 3 consumes both selected dense
configurations produced by Experiment 2:

```bash
.venv/bin/python tools/run_retrieval_paper_experiments.py \
  --experiments 2 3 \
  --ingestion-model qwen3-small \
  --ingestion-model gemma \
  --benchmark atant --benchmark locomo \
  --benchmark longmemeval --benchmark longmemeval_s_cleaned \
  --output-root artifacts/evaluation_results/reviewer_full
```

To rerun Experiment 3 against existing Experiment 2 outputs, use
`--experiments 3` with the same output root. The public runner executes the
`any` and `every` tracks into separate subdirectories and passes
`selected_any.json` and `selected_every.json` explicitly. Direct invocation
also accepts `--experiment2-selection PATH` and
`--selection-objective any|every`.

The embedding model and generated tag vectors use the same offline caches as
Experiment 2: `data/model_cache/huggingface/` and
`data/model_cache/tag_embeddings/`. Add `--allow-download` to the public
runner only when the pinned model is absent.

## Metrics and selection

- **At least one evidence note** measures whether the filter preserves enough
  evidence to make the question answerable.
- **Every evidence note** measures whether all labeled evidence survives.
- **Mean evidence recall** is the average fraction of labeled evidence
  retained.
- **Mean candidates** counts generated notes for every benchmark.
- **Corpus removed** measures how much material is excluded before ranking.

Seven LoCoMo queries have no valid mapped evidence session and are excluded,
giving 1,979 evaluable queries. Positive LongMemEval metrics exclude
abstentions, giving 479 oracle queries, 470 Qwen S-Cleaned queries, and 405
Gemma S-Cleaned queries.

The same stable case-level development split as Experiment 2 is used. Within
each track, a condition must remain within 0.5 percentage points of the best
per-benchmark development value for that track's objective. The qualifying
condition with the smallest macro candidate fraction is selected. Ranking and
answering later compare the two frozen tracks using development results; the
held-out split is reserved for final reporting. The superseded historical run
chose:

- **Qwen3-small:** add 5W candidates only when tag plus body returns nothing.
- **Gemma:** add 5W candidates when tag plus body returns at most one unit.

## Current two-track result

The development rule selects the unexpanded `tags` condition for both tracks
and both ingestion models. This is a substantive Experiment 3 result: body and
5W expansion recover evidence, but their development gains remain inside the
predeclared 0.5-point coverage band while they retain more notes. The complete
ablation remains available for ranking and downstream answering.

| Model | Track | Experiment 2 base | Experiment 3 selected condition |
| --- | --- | --- | --- |
| Qwen3-small | Answerability first | `dense_full_path`, 0.15 | `tags` |
| Qwen3-small | Completeness first | `dense_level_max`, 0.15 | `tags` |
| Gemma | Answerability first | `dense_full_path`, 0.20 | `tags` |
| Gemma | Completeness first | `dense_level_max`, 0.10 | `tags` |

### Held-out selected-filter values

| Model | Track | Benchmark | Any gold | Every gold | Mean recall | Notes kept |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Qwen3-small | Answerability | ATANT | 99.46% | 96.62% | 98.48% | 73.42% |
| Qwen3-small | Answerability | LoCoMo | 99.73% | 99.09% | 99.52% | 77.25% |
| Qwen3-small | Answerability | LongMemEval oracle | 100.00% | 99.72% | 99.86% | 93.77% |
| Qwen3-small | Answerability | LongMemEval-S-cleaned | 99.68% | 99.36% | 99.52% | 39.15% |
| Qwen3-small | Completeness | ATANT | 99.85% | 99.16% | 99.59% | 83.38% |
| Qwen3-small | Completeness | LoCoMo | 99.89% | 99.63% | 99.79% | 83.50% |
| Qwen3-small | Completeness | LongMemEval oracle | 100.00% | 100.00% | 100.00% | 97.43% |
| Qwen3-small | Completeness | LongMemEval-S-cleaned | 100.00% | 100.00% | 100.00% | 63.61% |
| Gemma | Answerability | ATANT | 98.16% | 91.33% | 95.33% | 63.25% |
| Gemma | Answerability | LoCoMo | 99.09% | 97.92% | 98.61% | 58.44% |
| Gemma | Answerability | LongMemEval oracle | 99.44% | 99.44% | 99.44% | 86.74% |
| Gemma | Answerability | LongMemEval-S-cleaned | 99.63% | 99.26% | 99.44% | 20.53% |
| Gemma | Completeness | ATANT | 100.00% | 99.69% | 99.87% | 92.19% |
| Gemma | Completeness | LoCoMo | 99.73% | 99.25% | 99.58% | 84.44% |
| Gemma | Completeness | LongMemEval oracle | 100.00% | 100.00% | 100.00% | 99.19% |
| Gemma | Completeness | LongMemEval-S-cleaned | 100.00% | 100.00% | 100.00% | 81.92% |

### Expansion findings

The `at most two` 5W gate raises held-out ATANT any-gold coverage to 100% for
both answerability-first tracks. It retains 75.85% of Qwen ATANT notes and
69.88% of Gemma ATANT notes, compared with 73.42% and 63.25% for their bases.
It does not recover the remaining answerability-first misses on every other
benchmark because their base candidate sets already exceed the gate.

Unconditional 5W expansion reaches 100% held-out any-gold coverage on all four
benchmarks for both models. Its cost is high: for example, Qwen S-Cleaned rises
from 39.15% to 91.55% of notes retained, and Gemma rises from 20.53% to 89.71%.

For the completeness-first tracks, adding one-term body matches raises held-out
LoCoMo every-gold coverage to 100% for both models, but Qwen note retention
rises from 83.50% to 93.35% and Gemma from 84.44% to 95.12%. These recovery
conditions remain recorded for later ranking and answering comparisons even
though they are not the development-selected filters.

## Historical recovery progression (superseded)

This table reports all-query at-least-one-evidence coverage. The last column
uses each model's development-selected 5W policy.

| Model | Benchmark | Lexical tags | Dense tags | Lexical + dense | + note body | + selected 5W |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-small | ATANT | 88.28% | 99.51% | 99.51% | 99.73% | **99.89%** |
| Qwen3-small | LoCoMo | 100.00% | 100.00% | 100.00% | 100.00% | **100.00%** |
| Qwen3-small | LongMemEval oracle | 99.37% | 100.00% | 100.00% | 100.00% | **100.00%** |
| Qwen3-small | LongMemEval-S-cleaned | 99.36% | 100.00% | 100.00% | 100.00% | **100.00%** |
| Gemma | ATANT | 84.20% | 98.58% | 98.96% | 99.56% | **99.95%** |
| Gemma | LoCoMo | 100.00% | 100.00% | 100.00% | 100.00% | **100.00%** |
| Gemma | LongMemEval oracle | 98.96% | 100.00% | 100.00% | 100.00% | **100.00%** |
| Gemma | LongMemEval-S-cleaned | 99.26% | 100.00% | 100.00% | 100.00% | **100.00%** |

On ATANT, the dense filter reduces complete misses from 215 to 9 for Qwen and
from 290 to 26 for Gemma. The lexical union leaves 9 and 19 misses. Note-body
matching reduces those to 5 and 8; the selected 5W gates leave 2 Qwen and 1
Gemma misses across all queries.

## Historical selected filter: coverage and cost

These descriptive all-query results use the model-specific policy selected
on development cases.

| Model | Benchmark | Evaluable | At least one | Every evidence note | Mean evidence recall | Mean candidates | Corpus removed |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-small | ATANT | 1,835 | 99.89% | 97.44% | 99.09% | 4.67 notes | 25.28% |
| Qwen3-small | LoCoMo | 1,979 | 100.00% | 100.00% | 100.00% | 27.70 sessions | 0.03% |
| Qwen3-small | LongMemEval oracle | 479 | 100.00% | 100.00% | 100.00% | 1.90 sessions | 0.00% |
| Qwen3-small | LongMemEval-S-cleaned | 470 | 100.00% | 100.00% | 100.00% | 42.29 sessions | 11.12% |
| Gemma | ATANT | 1,835 | 99.95% | 93.68% | 97.48% | 4.20 notes | 32.63% |
| Gemma | LoCoMo | 1,979 | 100.00% | 100.00% | 100.00% | 27.69 sessions | 0.09% |
| Gemma | LongMemEval oracle | 479 | 100.00% | 100.00% | 100.00% | 1.90 sessions | 0.00% |
| Gemma | LongMemEval-S-cleaned | 405 | 100.00% | 100.00% | 100.00% | 39.09 sessions | 17.71% |

The selected filters preserve at least one evidence note for every development
query. On held-out histories, ATANT coverage is 99.85% for Qwen and 99.92%
for Gemma, and it is 100% for the other three benchmark conditions.

Every-note ATANT coverage remains lower because ATANT supplies answer strings
rather than official note IDs. Repeated strings can mark several contextual
notes even when one retained note directly answers the question. LoCoMo and
LongMemEval use exact source annotations and reach 100% every-evidence
coverage under the selected filter.

## Historical 5W gate ablation and coverage ceiling

The broader `at most two candidates` gate was retained as an exploratory
coverage ceiling because it was identified during full-result analysis rather
than selected only from development results.

| Model | 5W gate | ATANT at least one | Every marked note | Mean candidates | Corpus removed |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen3-small | Empty only — selected | 99.89% | 97.44% | 4.67 | 25.28% |
| Qwen3-small | At most 1 | 99.89% | 97.49% | 4.69 | 24.80% |
| Qwen3-small | At most 2 | **100.00%** | 97.66% | 4.74 | 23.90% |
| Qwen3-small | Always | **100.00%** | 98.47% | 5.03 | 19.63% |
| Gemma | Empty only | 99.78% | 93.30% | 4.09 | 34.52% |
| Gemma | At most 1 — selected | 99.95% | 93.68% | 4.20 | 32.63% |
| Gemma | At most 2 | **100.00%** | 94.55% | 4.33 | 30.28% |
| Gemma | Always | **100.00%** | 96.62% | 4.85 | 22.56% |

The at-most-two gate also reaches 100% on the held-out ATANT cases for both
models. It does not expand large S-Cleaned histories because their tag-plus-
body candidate sets already exceed two. It remains an exploratory result and
must not replace the development-selected result in the main paper table.

## Historical remaining selected-filter cases

The Qwen selected filter misses two ATANT queries:

- “What device did I get?” The EpiPen note is absent from both direct channels,
  while two unrelated candidates prevent the empty-only 5W fallback.
- “What cadence are we trying?” The `monthly dinners` note is missed while two
  other relationship notes survive, again preventing the empty-only fallback.

The Gemma selected filter misses one ATANT query:

- “What did I finish at the end?” Two woodworking notes survive, but neither
  is the labeled completion note. Because the candidate count is two, the
  selected at-most-one gate does not expand the `what` facet.

All three are recovered by the exploratory at-most-two 5W gate. They are
gating misses rather than ingestion omissions.

## Current conclusion

Dense tags provide nearly all of the selected filtering value. Body and 5W
channels demonstrate recoverability, including a 100% any-evidence ceiling,
but generally add too many notes to win under the frozen development rule.
This supports the narrower claim that ingestion produces useful routing tags:
the text and facet channels are mostly redundant with those tags at the
filtering stage. It does not by itself establish note-level answer sufficiency,
ranking quality, downstream answer accuracy, or efficient pruning, because
several selected filters still retain a large fraction of their corpora.
The answerability-first tag filters provide the compact candidate sets; the
completeness-first filters preserve more multi-note evidence. Later ranking
and answering should compare both selected tracks plus the explicit recovery
conditions rather than silently choosing from held-out filtering results.

## Source artifacts

- `artifacts/evaluation_results/reviewer_full/qwen3-small/tag_text_fusion/any/`
- `artifacts/evaluation_results/reviewer_full/qwen3-small/tag_text_fusion/every/`
- `artifacts/evaluation_results/reviewer_full/gemma/tag_text_fusion/any/`
- `artifacts/evaluation_results/reviewer_full/gemma/tag_text_fusion/every/`

## Qwen S-cleaned full-500 correction (2026-11-01)

The corrected rerun evaluates all 500 cases and 479 positive exact-note
questions, using Experiment 2's `dense_full_path` threshold-0.15 selection.
The answerability-first and completeness-first tracks are identical for this
single-benchmark rerun.

| Condition | Any exact note | Every exact note | Mean candidates | Notes kept |
| --- | ---: | ---: | ---: | ---: |
| Selected dense tags | 99.79% | 99.58% | 99.05 | 39.99% |
| Dense tags + one-term body union | 99.79% | 99.58% | 152.84 | 61.62% |
| Always-on 5W expansion | 100.00% | 100.00% | 229.25 | 92.30% |

Body matching does not recover the remaining dense-tag misses. Always-on 5W
expansion proves a 100% coverage ceiling, but retains almost the whole corpus,
so it is not a useful primary filter. Corrected artifacts are under
`artifacts/evaluation_results/reviewer_full/qwen3-small/tag_text_fusion_full500/`.
