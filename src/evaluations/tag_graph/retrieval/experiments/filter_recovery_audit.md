# Model-agnostic filter recovery audit

## Question

Why does the frozen universal top-96 filter omit two Gemma LoCoMo gold notes,
and can a general recovery rule restore them without reverting to a
model-specific configuration or retaining every note?

Candidate construction is label-free. Gold labels are used only to measure
survival and to diagnose the already observed standard-pool misses.

## Run

Run once for each ingestion model:

```bash
.venv/bin/python -m \
  src.evaluations.tag_graph.retrieval.experiments.filter_recovery_audit \
  --ingestion-model qwen3-small \
  --corpus-root data/four_pass_ingestion/relation_hierarchy_v1 \
  --output-dir \
  artifacts/evaluation_results/reviewer_full/qwen3-small/filter_recovery_audit
```

Change both occurrences of `qwen3-small` to `gemma` for the second run. Each
directory contains `per_query.csv`, `summary.csv`, `standard_misses.csv`, and
`run.json`.

## Miss analysis

Both misses are annotated LoCoMo supporting turns, but neither directly states
the complete answer.

1. “What kind of games has James tried to develop?” has three annotated
   turns. The omitted turn is John's generic invitation to discuss James's
   gaming/coding projects. It has no lexical overlap with the query, weak tag
   similarity, and body-embedding rank 98 of 689.
2. “How old is Jolene?” has ten annotated inferential supports. The omitted
   turn says that balance and strength help with challenges; it mentions
   neither age nor school. It shares the person/facet context, but its
   body-embedding rank is 518 of 681.

The misses therefore cannot be repaired by merely lowering one tag threshold.
One needs global semantic recovery for the first and lexical/entity-context
recovery for the second.

## General recovery rule

The tested conservative rule uses no model identity and no gold labels:

1. start with the frozen top-96 standard pool;
2. retain every note with at least one morphologically normalized,
   stopword-filtered query/body term overlap; and
3. add the top 128 whole-note body embeddings globally.

This rule is implemented as `conservative_recovery_candidates` under
`src/methods/tag_graph/retrieval/compact_filtering.py`.

## Held-out result

| Model | Benchmark | Standard every-gold | Standard kept | Recovery every-gold | Recovery kept |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen3-small | LoCoMo | 100.000% | 93.27% | **100.000%** | 93.57% |
| Qwen3-small | Oracle | 100.000% | 98.20% | **100.000%** | 99.48% |
| Qwen3-small | S-Cleaned | 100.000% | **71.73%** | **100.000%** | 83.39% |
| Gemma | LoCoMo | 99.893% | **88.74%** | **100.000%** | 91.69% |
| Gemma | Oracle | 100.000% | 97.92% | **100.000%** | 99.28% |
| Gemma | S-Cleaned | 100.000% | **66.00%** | **100.000%** | 80.90% |

Across all exact-evidence evaluation queries, the standard policy has 100%
micro every-gold survival for Qwen and 99.921% for Gemma. The recovery policy
reaches 100% for both. Its cost is meaningful: micro note retention rises from
91.26% to 93.12% for Qwen and from 87.23% to 91.43% for Gemma. The largest
increase is on S-Cleaned, where the recovery channel adds 11.66 points for
Qwen and 14.89 points for Gemma despite no standard-filter misses.

## Decision and validity

Keep the top-96 policy as the primary universal filter. Report the conservative
recovery rule as a model-agnostic all-gold operating point and the all-notes
condition as the absolute ceiling.

The recovery rule was designed after inspecting the two evaluation misses, so
its 100% result is descriptive rather than a clean untouched-test estimate.
It must not replace the primary held-out number without a newly frozen split
or external validation. Experiment 5 can nevertheless compare standard,
recovery, and all-notes contexts to determine whether the additional annotated
supports improve answer accuracy enough to justify their token cost.
