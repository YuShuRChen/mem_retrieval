# Experiment 2: query-to-tag matching

> **Result status:** Complete for the final Qwen3-small and Gemma corpora. Only
> complete LongMemEval-S-cleaned cases are included: 490 for Qwen3-small and
> 423 for Gemma.

Report date: 2026-10-13

**Paired runner:** `query_to_tag_matching.py`

## What this experiment tests

This experiment measures the tag-only filtering stage:

```text
query -> normalize words -> compare query with tags -> collect linked notes or sessions
```

It does not search note bodies and does not rank the resulting candidates. It
asks whether gold evidence remains reachable using tags alone and how much of
the corpus the filter removes.

The normalization sweep changes how query and tag words are normalized while
holding the matcher fixed. The tag selection sweep changes how tag paths are
scored and selected. The primary condition uses morphological normalization,
bounded WordNet expansion, and every positively matching tag. Fixed tag
budgets are secondary diagnostics.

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

The runner writes one independent result tree per ingestion model under
`artifacts/evaluation_results/reviewer_full/<model>/query_to_tag_matching/`.
Each tree contains `summary.csv`, `summary.md`, `run.json`, miss tables, and raw
outputs for normalization, budget diagnostics, and all-matching conditions.

## Metrics

- **At least one gold**: the filter retains one or more annotated notes or
  sessions. This is the maximum possible success rate for later ranking.
- **Every gold**: the filter retains all annotated notes or sessions. This is
  stricter for questions that need several sources.
- **Mean gold recall**: the average fraction of annotated sources retained.
- **Mean candidates**: notes for ATANT and sessions for the other benchmarks.
- **Corpus removed**: the mean fraction excluded before ranking.

Seven LoCoMo queries have no valid mapped gold session and are excluded, so its
denominator is 1,979 rather than 1,986.

## Primary result: every positively matching tag

The primary condition uses morphological normalization plus bounded WordNet
matching and takes the union of every positively matching tag.

| Ingestion model | Benchmark | Evaluable | At least one gold | Every gold | Mean gold recall | Mean candidates | Corpus removed |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-small | ATANT | 1,835 | 88.28% | 75.04% | 80.72% | 2.14 notes | 65.83% |
| Qwen3-small | LoCoMo | 1,979 | 100.00% | 99.95% | 99.97% | 27.59 sessions | 0.45% |
| Qwen3-small | LongMemEval oracle | 500 | 99.60% | 97.00% | 98.49% | 1.87 sessions | 1.51% |
| Qwen3-small | LongMemEval-S-cleaned | 490 | 99.39% | 97.55% | 98.63% | 26.32 sessions | 44.57% |
| Gemma | ATANT | 1,835 | 84.20% | 72.92% | 77.90% | 2.08 notes | 66.76% |
| Gemma | LoCoMo | 1,979 | 100.00% | 100.00% | 100.00% | 27.56 sessions | 0.56% |
| Gemma | LongMemEval oracle | 500 | 99.00% | 97.00% | 98.17% | 1.86 sessions | 1.83% |
| Gemma | LongMemEval-S-cleaned | 423 | 99.53% | 97.16% | 98.64% | 20.43 sessions | 56.89% |

Tag-only matching is close to the Experiment 1 evidence ceiling on both
LongMemEval variants. It is not sufficient as the final filter. On ATANT it
misses every gold note for 215 Qwen queries and 290 Gemma queries because the
question and generated tags often use different concepts. On LoCoMo, its 100%
coverage comes from retaining almost the entire history, so it performs little
useful filtering.

Qwen tags are more reachable on ATANT: their at-least-one coverage is 4.08
points higher than Gemma. The two models are otherwise close in tag-only gold
survival, with small differences in how many S-cleaned sessions they retain.

## Normalization result

Morphological normalization consistently helps ATANT and LongMemEval without
materially changing LoCoMo. Each cell is `at least one / every gold`.

| Model | Benchmark | Exact words | Morphological normalization |
| --- | --- | ---: | ---: |
| Qwen3-small | ATANT | 84.85% / 72.15% | **86.38% / 73.68%** |
| Qwen3-small | LoCoMo | 100.00% / 99.95% | 100.00% / 99.95% |
| Qwen3-small | LongMemEval oracle | 97.80% / 92.00% | **99.00% / 95.60%** |
| Qwen3-small | LongMemEval-S-cleaned | 98.37% / 92.65% | **99.18% / 96.73%** |
| Gemma | ATANT | 79.46% / 68.66% | **81.69% / 70.95%** |
| Gemma | LoCoMo | 100.00% / 100.00% | 100.00% / 100.00% |
| Gemma | LongMemEval oracle | 97.00% / 90.80% | **98.00% / 95.60%** |
| Gemma | LongMemEval-S-cleaned | 98.35% / 91.25% | **98.82% / 95.74%** |

This supports using morphological normalization as the shared deterministic
preprocessing step.

## Fixed-budget diagnostic

A 20-tag budget with the hybrid, specificity-aware, branch-diverse selector
shows the coverage-versus-reduction tradeoff. Each coverage cell is `at least
one / every gold`.

| Model | Benchmark | Coverage | Mean candidates | Corpus removed |
| --- | --- | ---: | ---: | ---: |
| Qwen3-small | ATANT | 88.28% / 74.93% | 2.13 notes | 66.00% |
| Qwen3-small | LoCoMo | 95.15% / 87.37% | 10.49 sessions | 61.37% |
| Qwen3-small | LongMemEval oracle | 99.60% / 94.80% | 1.84 sessions | 2.11% |
| Qwen3-small | LongMemEval-S-cleaned | 97.76% / 87.55% | 8.73 sessions | 81.53% |
| Gemma | ATANT | 84.20% / 72.81% | 2.06 notes | 66.96% |
| Gemma | LoCoMo | 94.29% / 86.71% | 11.17 sessions | 58.84% |
| Gemma | LongMemEval oracle | 99.00% / 95.60% | 1.84 sessions | 2.19% |
| Gemma | LongMemEval-S-cleaned | 98.58% / 87.71% | 9.02 sessions | 80.95% |

The budgeted selector removes substantially more material from LoCoMo and
S-cleaned, but it also lowers every-gold coverage. The paper therefore treats
this as a tradeoff diagnostic rather than the primary result.

## Conclusion

Morphological normalization and bounded WordNet expansion improve tag-only
reachability, especially for ATANT and LongMemEval. Using every positive tag
keeps gold survival high but provides almost no reduction on LoCoMo. ATANT
still has a large vocabulary gap. Experiment 3 therefore adds note-body text
as a benchmark-agnostic fallback while preserving the tag matches as the
first candidate tier.

## Source artifacts

- `artifacts/evaluation_results/reviewer_full/qwen3-small/query_to_tag_matching/`
- `artifacts/evaluation_results/reviewer_full/gemma/query_to_tag_matching/`
