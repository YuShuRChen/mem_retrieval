# Exploratory LongMemEval v6 query-to-tag retrieval comparison

## Question and scope

This experiment separates tag retrieval from session retrieval:

```text
query -> candidate tag nodes -> attached sessions -> session ranker
```

It uses the frozen Qwen3-small LongMemEval-S-cleaned v6 corpus and the same
490 evaluable cases as the earlier filtering work: 399 development and 91
previously inspected test cases. The ten cases with substantive user turns
skipped by the historical adapter are excluded.

> Some LongMemEval session fragments are assistant-first or otherwise non-alternating. The v6 normalization assumed user-first alternating turns, so role attribution and note coverage for those fragments are imperfect. We report the frozen v6 result as preliminary and will provide a role-aware rerun.

LongMemEval labels gold sessions, not gold tags. A "gold tag hit" below means
that a selected tag reaches a gold session; it does not establish that the tag
itself is semantically required for the answer.

## Candidate representation and strategies

The five-W category is retained as a facet above each stored path:

```text
what : recommendation / instant_pot / chickpea_spinach_tagine / cooking_time
facet  level 1         level 2       level 3                    level 4
```

Each prefix node records all sessions beneath it. Full-path candidates record
sessions attached to that exact path. Query and node terms use the same
conservative plural and `-ing` normalization as the existing filter.

The sweep compares:

- fixed path depths 1 through 5;
- complete tag paths;
- deepest confident level with level-2/level-1 backoff;
- mixed-depth nodes;
- mixed-depth nodes with a small depth and query-facet bonus plus a popularity
  penalty;
- ordinary and branch-diverse top-k selection.

Tag budgets are 1, 3, 5, 10, 20, and 50. Selected tags are expanded to
sessions, then unioned with body-token candidates. The fixed session ranker is
also evaluated with tag-source bonuses from 0 through 0.4. Gold labels are
used only for evaluation and development selection.

## Candidate-tag results

The table shows representative development points. "Tag all gold" is the
fraction of queries for which selected tags reach every annotated gold
session. The final columns add the unchanged body fallback.

| Tag strategy | Budget | Mean tag sessions | Tag all gold | Tag any gold | Mean body-union sessions | Body-union all gold |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Body only | 0 | 0.00 | 0.0% | 0.0% | 35.18 | 99.25% |
| Current flattened tag matcher | unrestricted | 18.03 | 95.49% | 99.00% | 35.64 | 99.50% |
| Specificity score | 1 | 1.02 | 29.07% | 81.20% | 35.18 | 99.25% |
| Full path | 5 | 2.60 | 68.42% | 89.97% | 35.20 | 99.25% |
| Full path | 10 | 4.26 | 76.94% | 94.74% | 35.24 | 99.25% |
| Full path | 20 | 7.60 | 83.71% | 96.74% | 35.30 | 99.25% |
| Fixed level 2 | 50 | 9.84 | 88.22% | 95.74% | 35.41 | 99.50% |
| Diverse full paths | 50 | 14.98 | 94.49% | 99.00% | 35.48 | 99.50% |
| Diverse specificity score | 50 | 15.01 | 94.49% | 99.00% | 35.47 | 99.50% |

The tag stage has a clear budget curve. One selected node reaches at least one
gold session in 81.2% of development queries; five full paths reach at least
one in 90.0%. Reaching every gold session requires a much larger budget.
Branch diversity matters mostly at the 50-tag ceiling.

The development-selected coverage configuration is diverse specificity
ranking with a 50-tag ceiling. On the descriptive test split, it reaches all
gold sessions through tags for 83/91 queries (91.21%) and at least one for
89/91 (97.80%), using 14.92 sessions on average. With body fallback, it retains
all gold sessions for 88/91 and keeps 34.73 sessions. The current flattened
tag matcher has the same body-union ceiling and keeps 34.85 sessions. Thus the
explicit tag stage reduces tag-derived sessions by about 17%, but total
candidate reduction is small because body matching dominates the union.

## Ranking results

The strongest development ranking configuration uses level-2 prefixes, a
50-tag ceiling, and a 0.2 binary bonus for sessions reached by those tags.
There are only 30.88 positive level-2 candidates per development query on
average, so the ceiling usually retains every positive level-2 match.

| Configuration | Development all gold @5 | Development MRR@5 | Test all gold @5 | Test MRR@5 |
| --- | ---: | ---: | ---: | ---: |
| Current score, no candidate-tag bonus | 346/399 (86.72%) | 0.9166 | 75/91 (82.42%) | 0.8804 |
| Level 2, budget 20, bonus 0.1 | 348/399 (87.22%) | 0.9213 | 77/91 (84.62%) | 0.8974 |
| **Level 2, budget 50, bonus 0.2** | **353/399 (88.47%)** | **0.9204** | **76/91 (83.52%)** | **0.8965** |

Against the baseline, the selected setting gains all-gold@5 in eight
development cases and loses one; gold recall rises in thirteen and falls in
two. On the inspected test split it gains one all-gold case and loses none;
first-gold reciprocal rank improves in five cases and falls in none. The
[selected per-query file](../artifacts/evaluation_results/tag_candidates/qwen3-small_v6_s_cleaned/selected_per_query.csv)
records those changes and the selected level-2 tags.

Full-path and mixed-depth bonuses do not improve development all-gold@5.
Their selected tags are useful for candidate coverage but are too sparse or
noisy to serve as a blanket ranking priority. Strict or large bonuses also
hurt: the useful signal is a moderate level-2 prior, while body evidence must
remain able to outrank tag candidates.

## Interpretation

The experiment supports two separate conclusions:

1. Explicit query-to-tag retrieval provides a measurable tag budget curve and
   interpretable tag candidates. It only slightly reduces the final candidate
   set once body fallback is included.
2. Level-2 prefix matches are useful as a ranking feature. They work better as
   a soft bonus than as a standalone filter.

The level-2 result is exploratory rather than a final estimate. The test split
was inspected during earlier iterations, this sweep compares many development
configurations, and the source corpus retains the v6 role-attribution caveat.
The [candidate summary](../artifacts/evaluation_results/tag_candidates/qwen3-small_v6_s_cleaned/candidate_summary.csv),
[ranking summary](../artifacts/evaluation_results/tag_candidates/qwen3-small_v6_s_cleaned/ranking_summary.csv),
and [run metadata](../artifacts/evaluation_results/tag_candidates/qwen3-small_v6_s_cleaned/summary.json)
contain the complete sweep.

## Reproduction

```bash
python -m src.evaluations.evaluate_tag_candidates \
  --dataset benchmark/longmemeval/longmemeval_s_cleaned.json \
  --corpus-root data/four_pass_ingestion/longmemeval/longmemeval_s_cleaned/tag_graph/openai/qwen3-small \
  --output-dir artifacts/evaluation_results/tag_candidates/qwen3-small_v6_s_cleaned \
  --tag-budgets 1 3 5 10 20 50 \
  --bonuses 0 0.05 0.1 0.2 0.4 \
  --max-depth 5 --test-fraction 0.2
```
