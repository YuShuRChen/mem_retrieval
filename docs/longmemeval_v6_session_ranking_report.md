# Preliminary LongMemEval v6 session-ranking comparison

## Question and method

Can a smaller candidate set improve a fixed ranker's top-k evidence coverage
enough to offset gold sessions lost during filtering? This first comparison
uses the same frozen Qwen3-small LongMemEval-S-cleaned corpus and exclusions as
the [filtering report](longmemeval_v6_session_filter_report.md): 490 cases,
split into 399 development and 91 previously inspected held-out cases.

> Some LongMemEval session fragments are assistant-first or otherwise non-alternating. The v6 normalization assumed user-first alternating turns, so role attribution and note coverage for those fragments are imperfect. We report the frozen v6 result as preliminary and will provide a role-aware rerun.

The ranker gives each matching query word its session-level IDF contribution
from note bodies and tags, with equal weight for both channels. Morphological
comparison uses the shared conservative forms from the filtering study. Scores
and IDF statistics are calculated from **all** indexed sessions before applying
any filter, so a surviving session has the same score in every comparison.
The filters require at least one query-word overlap; ties break by session ID.
No gold labels or answer-generation calls enter ranking. This is a simple
session scorer, not the production graph or note ranker.

We measure whether the first k ranked sessions contain every annotated gold
session (all gold), at least one (any gold), and the fraction of gold sessions
retained. A case with more than k gold sessions cannot achieve all-gold@k.

## Held-out results

| Candidate set | Mean sessions kept | All-gold filter ceiling | All gold @3 | All gold @5 | Any gold @5 | All gold @10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All indexed | 48.46 | 91/91 | 66/91 | 75/91 | 90/91 | 80/91 |
| Body overlap | 34.43 | 88/91 | 66/91 | 75/91 | 90/91 | 80/91 |
| Tag overlap | 18.03 | 85/91 | 65/91 | 75/91 | 89/91 | 80/91 |
| Body or tag overlap | 34.85 | 88/91 | 66/91 | 75/91 | 90/91 | 80/91 |

At top 1, all four inputs have the same result: 73/91 contain at least one
gold session and 23/91 contain every gold session. The full
[metric table](../artifacts/evaluation_results/session_ranking/qwen3-small_v6_s_cleaned_morphological/summary.csv)
also includes development results and mean gold recall at each cutoff.

With this scorer, **fewer candidates did not improve aggregate top-k gold
coverage**. Body and union filtering remove mostly low-scoring sessions, so
their all-gold results match ranking all sessions despite lower filter ceilings.
Tag filtering changes the top-k lists more often: at k=5, it gains one
all-gold case and loses one. The lost case, `195a1a1b`, has its only gold
session excluded by tag filtering; no ranker can recover it. At k=10, tag
filtering recovers all six museum sessions in `gpt4_7abb270c` but again loses
`195a1a1b`, leaving the aggregate count unchanged.

The scorer uses the same token evidence as the filters, so this result cannot
rule out a benefit with a different ranker, such as graph-aware or semantic
session scoring. In particular, this run does not measure answer quality or
note-level evidence ordering. The held-out split had already been inspected
during filter development, so these figures are descriptive, not an unbiased
final test.

## Parent and grandparent expansion

I also tested adding sessions beneath the parent or grandparent of a
**query-matched tag path**. A parent is the tag path with its last component
removed; a grandparent removes two. One-component roots are excluded. Body-only
matches do not seed tag expansion. The same ranker and full-corpus IDF scores
are used after expansion.

| Candidate set | Dev all-gold ceiling | Mean dev candidates | Test all-gold ceiling | Mean test candidates | Test all gold @5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tags, no expansion | 381/399 | 18.03 | 85/91 | 18.03 | 75/91 |
| Tags, parent | 390/399 | 34.79 | 87/91 | 33.92 | 76/91 |
| Tags, through grandparent | 393/399 | 35.87 | 88/91 | 35.05 | 76/91 |
| Body or tags, no expansion | 397/399 | 35.64 | 88/91 | 34.85 | 75/91 |
| Body or tags, parent | 398/399 | 41.19 | 88/91 | 40.36 | 75/91 |
| Body or tags, through grandparent | 399/399 | 41.71 | 89/91 | 40.86 | 75/91 |

The extra coverage comes at a substantial candidate cost. Tag-parent expansion
roughly doubles the held-out candidate count; its top-5 gain is one query,
`195a1a1b`. The branch that restored that gold session was `goal/user`, which
also connects many unrelated goals. Another restored fragment in `6d550036`
used the same broad branch but did not reach top 5. The grandparent recovery
in `982b5123_abs` used `preference/experience`. These are weak semantic links,
so the current parent rule is not a compelling default. A future test could
limit expansion by branch frequency before trying a stronger ranker.

The [parent-expansion summary](../artifacts/evaluation_results/session_ranking/qwen3-small_v6_s_cleaned_parent_expansion/summary.csv)
records all three depths. Its generated per-query ranks are written to
`artifacts/evaluation_results/session_ranking/qwen3-small_v6_s_cleaned_parent_expansion/per_query.csv`.
This comparison inherits the inspected-test and v6 source caveats above.

The [run metadata](../artifacts/evaluation_results/session_ranking/qwen3-small_v6_s_cleaned_morphological/summary.json)
records corpus and code hashes. Generated per-query ranks at
`artifacts/evaluation_results/session_ranking/qwen3-small_v6_s_cleaned_morphological/per_query.csv`
show candidate counts, selected session IDs, and missed gold IDs.

The [two-tier tag-priority follow-up](longmemeval_v6_tag_prior_report.md)
tests whether putting tag-matched sessions ahead of body-only candidates
improves top-k evidence coverage.

## Reproduction

```bash
python -m src.evaluations.evaluate_session_ranking \
  --dataset benchmark/longmemeval/longmemeval_s_cleaned.json \
  --corpus-root data/four_pass_ingestion/longmemeval/longmemeval_s_cleaned/tag_graph/openai/qwen3-small \
  --output-dir artifacts/evaluation_results/session_ranking/qwen3-small_v6_s_cleaned_morphological \
  --normalization morphological --test-fraction 0.2 \
  --cutoffs 1 3 5 10
```

For the parent comparison, add `--parent-hops 0 1 2` and use output directory
`artifacts/evaluation_results/session_ranking/qwen3-small_v6_s_cleaned_parent_expansion`.
