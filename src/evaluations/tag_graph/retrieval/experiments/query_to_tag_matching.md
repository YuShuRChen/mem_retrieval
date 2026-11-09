# Experiment 2: query-to-tag filtering

> **Result status:** Complete for direct note-level lexical, dense, and
> lexical-plus-dense filtering on Qwen3-small and Gemma. The dense sweep covers
> both tag representations and cosine thresholds from 0.10 through 0.60.

> **Reporting scope:** The main four-benchmark held-out tables use the frozen
> 490-case Qwen S-Cleaned snapshot. The corrected Qwen full-500 S-Cleaned run
> is reported separately at the end because it is a single-benchmark
> confirmation, not a replacement joint selection. Experiment 5 uses the
> corrected 500-case corpus and its separately frozen universal filter.

> **Newer provisional Gemma rerun (2026-11-09):** The 487-case Experiment 2
> selections and development macros are recorded in
> [`gemma_487_provisional_20261109.md`](gemma_487_provisional_20261109.md).
> The tables below retain the earlier frozen cross-model selection.

Report date: 2026-10-13

**Paired runner:** `query_to_tag_matching.py`

## What this experiment tests

This experiment stops after tag filtering:

```text
query -> lexical or dense query-to-tag matching -> selected generated notes
```

Every generated note is a separate candidate on every benchmark. A tag match
selects only notes linked to that tag. It does not automatically include the
other notes from the same source session. The experiment does not search note
bodies, expand candidates through the hierarchy, or rank the selected notes.

For LoCoMo and LongMemEval, official source-turn evidence IDs are mapped to the
specific generated note derived from that turn. ATANT lacks official note IDs,
so Experiment 1's content-derived note labels are used. Unrelated notes from a
gold source session receive no relevance credit.

## Conditions

- **Lexical:** morphological normalization, bounded WordNet expansion, and all
  positively matching tags.
- **Dense:** cosine similarity between the query and complete tag paths using
  pinned `sentence-transformers/all-MiniLM-L6-v2` embeddings.
- **Union:** every note selected by either lexical or dense tag matching.

Selection is performed independently for each ingestion model using only
development histories. Experiment 2 preserves two predeclared tracks:

- **Answerability first:** remain within 0.5 percentage points of the best
  **any-gold-note** coverage on every benchmark, then keep the fewest notes.
- **Completeness first:** remain within 0.5 percentage points of the best
  **every-gold-note** coverage on every benchmark, then keep the fewest notes.

Dense-only and lexical-plus-dense configurations compete under both rules.
Later filtering, ranking, and answering experiments carry both tracks and may
choose between them using development results. Held-out answering results do
not participate in that choice.

## Metrics

- **Any gold note:** at least one exact evidence note survives filtering.
- **Every gold note:** all exact evidence notes survive filtering.
- **Mean gold-note recall:** the mean fraction of exact evidence notes retained.
- **Mean notes:** the mean number of generated notes retained per query.
- **Notes removed:** the mean fraction of indexed notes excluded before ranking.

Only evaluable queries enter the percentages. This gives 1,979 LoCoMo queries,
479 positive oracle LongMemEval queries, 470 completed positive S-Cleaned
queries for Qwen3-small, and 405 for Gemma. LongMemEval abstention cases have
no positive evidence note and are counted separately in the raw files.

## Selected configurations

The answerability-first track selects full-path matching and removes more
notes. The completeness-first track selects independent-level matching, where
each path's score is the maximum similarity to any individual hierarchy level.

| Ingestion model | Track | Configuration | Threshold |
| --- | --- | --- | ---: |
| Qwen3-small | Answerability first | `dense_full_path` | 0.15 |
| Qwen3-small | Completeness first | `dense_level_max` | 0.15 |
| Gemma | Answerability first | `dense_full_path` | 0.20 |
| Gemma | Completeness first | `dense_level_max` | 0.10 |

The lexical union does not win either track because it retains more notes
without enough development-coverage improvement.

### Answerability-first held-out results

| Model | Benchmark | Any gold | Every gold | Mean recall | Mean notes | Notes kept | Notes removed |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-small | ATANT | 99.46% | 96.62% | 98.48% | 4.55 | 73.42% | 26.58% |
| Qwen3-small | LoCoMo | 99.73% | 99.09% | 99.52% | 471.73 | 77.25% | 22.75% |
| Qwen3-small | LongMemEval oracle | 100.00% | 99.72% | 99.86% | 10.31 | 93.77% | 6.23% |
| Qwen3-small | LongMemEval-S-cleaned | 99.68% | 99.36% | 99.52% | 97.04 | 39.15% | 60.85% |
| Gemma | ATANT | 98.16% | 91.33% | 95.33% | 3.92 | 63.25% | 36.75% |
| Gemma | LoCoMo | 99.09% | 97.92% | 98.61% | 357.02 | 58.44% | 41.56% |
| Gemma | LongMemEval oracle | 99.44% | 99.44% | 99.44% | 9.50 | 86.74% | 13.26% |
| Gemma | LongMemEval-S-cleaned | 99.63% | 99.26% | 99.44% | 50.78 | 20.53% | 79.47% |

These are deliberately more aggressive filters. Experiment 3 tests whether
body and 5W recovery can restore their lost evidence while preserving much of
their candidate reduction.

### Completeness-first qualifying development configurations

| Model | Configuration | Threshold | Any gold | Every gold | Mean recall | Notes kept | Selected |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-small | dense level max | 0.15 | 100.00% | 99.86% | 99.94% | **83.24%** | yes |
| Qwen3-small | lexical + dense level max | 0.15 | 100.00% | 99.86% | 99.94% | 84.98% | no |
| Qwen3-small | dense level max | 0.10 | 100.00% | 99.91% | 99.96% | 92.40% | no |
| Qwen3-small | lexical + dense level max | 0.10 | 100.00% | 99.91% | 99.96% | 93.12% | no |
| Gemma | dense level max | 0.10 | 100.00% | 99.91% | 99.97% | **90.34%** | yes |
| Gemma | lexical + dense level max | 0.10 | 100.00% | 99.91% | 99.97% | 90.99% | no |

## All-query descriptive results

| Model | Benchmark | Any gold | Every gold | Mean recall | Mean notes | Notes kept | Notes removed | Zero candidates |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-small | ATANT | 99.89% | 99.24% | 99.64% | 5.19 | 83.48% | 16.52% | 0.05% |
| Qwen3-small | LoCoMo | 99.90% | 99.65% | 99.81% | 500.24 | 83.55% | 16.45% | 0.00% |
| Qwen3-small | LongMemEval oracle | 100.00% | 100.00% | 100.00% | 10.67 | 97.38% | 2.62% | 0.00% |
| Qwen3-small | LongMemEval-S-cleaned | 100.00% | 100.00% | 100.00% | 160.81 | 64.92% | 35.08% | 0.00% |
| Gemma | ATANT | 100.00% | 99.67% | 99.87% | 5.69 | 91.97% | 8.03% | 0.00% |
| Gemma | LoCoMo | 99.75% | 99.29% | 99.60% | 506.94 | 84.59% | 15.41% | 0.00% |
| Gemma | LongMemEval oracle | 100.00% | 100.00% | 100.00% | 10.87 | 99.06% | 0.94% | 0.00% |
| Gemma | LongMemEval-S-cleaned | 100.00% | 100.00% | 100.00% | 204.63 | 82.60% | 17.40% | 0.00% |

## Held-out evaluation results

These are the completeness-first numbers carried forward beside the
answerability-first track above.

| Model | Benchmark | Any gold | Every gold | Mean recall | Mean notes | Notes kept | Notes removed | Zero candidates |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-small | ATANT | 99.85% | 99.16% | 99.59% | 5.15 | 83.38% | 16.62% | 0.08% |
| Qwen3-small | LoCoMo | 99.89% | 99.63% | 99.79% | 510.81 | 83.50% | 16.50% | 0.00% |
| Qwen3-small | LongMemEval oracle | 100.00% | 100.00% | 100.00% | 10.70 | 97.43% | 2.57% | 0.00% |
| Qwen3-small | LongMemEval-S-cleaned | 100.00% | 100.00% | 100.00% | 157.76 | 63.61% | 36.39% | 0.00% |
| Gemma | ATANT | 100.00% | 99.69% | 99.87% | 5.67 | 92.19% | 7.81% | 0.00% |
| Gemma | LoCoMo | 99.73% | 99.25% | 99.58% | 517.29 | 84.44% | 15.56% | 0.00% |
| Gemma | LongMemEval oracle | 100.00% | 100.00% | 100.00% | 10.92 | 99.19% | 0.81% | 0.00% |
| Gemma | LongMemEval-S-cleaned | 100.00% | 100.00% | 100.00% | 203.49 | 81.92% | 18.08% | 0.00% |

The selected filters retain every annotated evidence note on both LongMemEval
conditions. Remaining misses are confined to ATANT and LoCoMo. Qwen has two
complete ATANT misses and two complete LoCoMo misses across all queries; Gemma
has no complete ATANT miss and five complete LoCoMo misses. Per-query miss
details and gold-tag similarity margins are recorded in `selected_misses.csv`.

ATANT every-gold coverage is unusually strict because the benchmark does not
provide exact note IDs; repeated answer markers can label several contextual
notes. Any-gold coverage and mean recall are therefore reported beside it.

## Runtime

All tag-vector caches were warm. A standalone query embedding averaged 4.53 ms
for Qwen's run and 5.18 ms for Gemma's run. Batched evaluation embedding
averaged 0.66 ms and 0.59 ms per unique query. Dense scoring itself ranged from
about 0.006 ms on ATANT to 0.32 ms on S-Cleaned. The raw summaries report
embedding and scoring time separately for every benchmark and configuration.

## How to run it

From the repository root:

```bash
.venv/bin/python tools/run_retrieval_paper_experiments.py \
  --experiments 2 \
  --ingestion-model qwen3-small \
  --ingestion-model gemma \
  --benchmark atant --benchmark locomo \
  --benchmark longmemeval --benchmark longmemeval_s_cleaned \
  --output-root artifacts/evaluation_results/reviewer_full
```

`note` is now the public runner's default candidate unit. Pass
`--candidate-unit session` only to reproduce the earlier session-expanded
diagnostic. The complete run sweeps cosine thresholds from 0.10 through 0.60
and writes one result tree per ingestion model.

The model is stored under `data/model_cache/huggingface/`; derived tag vectors
are stored under `data/model_cache/tag_embeddings/`. Both directories are
excluded from Git. The dense run is offline by default; add
`--allow-model-download` only if the pinned model is absent.

## Source artifacts

- `artifacts/evaluation_results/reviewer_full/qwen3-small/query_to_tag_matching/note_filtering/`
- `artifacts/evaluation_results/reviewer_full/gemma/query_to_tag_matching/note_filtering/`

The `dense/` directories contain `selected_any.json` and
`selected_every.json`, corresponding per-query and miss files, the full
aggregate sweep summary, the development-selection table, and run manifests.
`selected.json` and `per_query.csv` remain compatibility aliases for the
completeness-first track. The `lexical/` directories contain the direct
note-level normalization diagnostic.

## Qwen S-cleaned full-500 correction (2026-11-01)

After the completion policy was corrected for the audited `success_empty`
interaction in `505af2f5`, Experiment 2 was rerun over all 500 Qwen3-small
cases. Retrieval percentages use the 479 questions with positive exact-note
labels; the other 21 remain available for downstream answering.

Both selection objectives choose `dense_full_path` at cosine threshold 0.15.
On the 320-query held-out partition used by this standalone filtering sweep,
it retains at least one exact note for 99.69% of questions and every exact
note for 99.38%, while retaining 39.12% of notes (60.88% removed). The two
missing evidence units are respectively 0.01 and 0.02 below the threshold.

Corrected artifacts are under
`artifacts/evaluation_results/reviewer_full/qwen3-small/query_to_tag_matching_full500/`.
