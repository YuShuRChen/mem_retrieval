# Experiment 3: tag and note-text candidate fusion

> **Result status:** The checked-in numbers are historical Qwen3-small preliminary results. The paper result requires the independent Qwen3-small and Gemma rerun, includes only complete cases, and saves each model under its own output directory. See `../EXPERIMENTS.md` for the canonical command and metric definitions.


Report date: 2026-10-09

**Paired runner:** `tag_text_fusion.py`

**Status:** Complete on the frozen `relation_hierarchy_v1` Qwen3-small
corpora for ATANT, LoCoMo, and LongMemEval oracle.

## Research question and hypotheses

**Research question:** How should tag-derived, note-text-derived, and 5W-facet
candidates be combined before ranking?

- **H1:** A note-text recovery channel will increase gold survival over
  tag-only filtering without greatly increasing candidate count.
- **H2:** When tag and note-text matching return no candidates, expansion by
  the query's 5W category will recover additional gold evidence at lower cost
  than unconditional facet expansion.

Both hypotheses are supported on ATANT. LoCoMo and LongMemEval oracle already
have nonempty, near-complete candidate sets, so the empty-only 5W fallback is
neutral on those benchmarks.

## Experimental protocol

| Item | Fixed choice |
| --- | --- |
| Corpus | `relation_hierarchy_v1`, Qwen3-small |
| Benchmarks | ATANT core and four stress splits; LoCoMo; LongMemEval oracle |
| Excluded benchmark | LongMemEval-S-cleaned |
| Candidate unit | Note for ATANT; source session for LoCoMo and LongMemEval oracle |
| Tag channel | All positively matching tags from Experiment 2's bounded WordNet-expanded matcher; no tag-count limit |
| Body channel | Morphological token overlap over note text with the tag header removed |
| Body thresholds | At least 1, 2, or 3 matching query terms |
| 5W inference | Explicit `who`, `what`, `when`, `where`, and `why`; `which` maps to `what`; `how long/often` maps to `when`; other `how` maps to `what` |
| Ranking | None; candidate membership only |
| Gold-label access | Gold annotations are consulted only after candidates are generated |
| Primary metric | Fraction of evaluable queries retaining at least one gold unit |
| Safety metrics | Every-gold survival and mean gold recall |
| Selectivity metrics | Mean candidate count and mean retained fraction |

The configuration carried into ranking is selected by maximizing any-gold
survival while rejecting broader expansions whose additional coverage
requires a large increase in retained candidates. These results use the
analyzed benchmark queries and are descriptive rather than a held-out estimate;
the selected rule must remain frozen for the later final evaluation.

## What this experiment tests

This experiment asks whether note text can recover gold evidence missed by
query-to-tag matching, and how much the added channel enlarges the candidate
set. It still evaluates filtering rather than final ranking.

The tag channel is frozen to Experiment 2's unbounded, WordNet-expanded tag
matcher. The body channel uses morphological token overlap against note text;
the tag header is excluded so the two channels remain distinct. Body overlap
thresholds of one, two, and three query words are evaluated.

The fusion strategies are:

- **Tags:** use only tag-derived candidates.
- **Body:** use only note-text candidates.
- **Union:** keep anything matched by either channel.
- **Intersection:** keep only candidates matched by both channels.
- **Two tier:** use union membership, record tag matches as tier 1, and record
  body-only matches as tier 2 for the later ranking experiment.
- **Adaptive fallback:** add body candidates only when the tag channel returns
  at most 0, 1, or 3 candidate units.
- **5W facet fallback:** infer `who`, `what`, `when`, `where`, or `why` from
  the question and add units carrying that tag facet when the two-tier filter
  is empty or contains at most one candidate. An always-expand condition is
  retained as a breadth diagnostic.

`union` and `two_tier` intentionally have identical filtering coverage. Their
difference becomes usable during ranking because `two_tier` retains channel
provenance and priority.

## How to run it

From the repository root:

```bash
.venv/bin/python -m \
  src.evaluations.tag_graph.retrieval.experiments.tag_text_fusion \
  --benchmark atant --benchmark locomo --benchmark longmemeval \
  --benchmark longmemeval_s_cleaned \
  --ingestion-model qwen3-small \
  --corpus-version main \
  --output-dir \
  artifacts/evaluation_results/reviewer_full/qwen3-small/tag_text_fusion
```

Add `--smoke` for one case and at most five queries per benchmark condition.
Use repeated `--strategy`, `--body-overlap`, or
`--fallback-tag-threshold` arguments to select part of the sweep.

The output directory contains:

- `summary.csv` and `summary.md` with every aggregate condition;
- `per_query.csv` with one compact row per query and condition;
- `queries.csv` with query text and annotations stored once per query;
- `channel_candidates.csv` with the exact tag and body candidate IDs stored
  once per query and channel setting;
- `paired_changes.csv` with every coverage gain or loss relative to tags;
- `two_tier_body_o1_any_gold_misses.csv` with every remaining primary-filter
  miss and its failure class;
- `two_tier_body_o1_facet_if_empty_any_gold_misses.csv` with the misses after
  the conservative 5W fallback; and
- `run.json` and `figures/coverage_vs_candidate_fraction.svg`.

## Primary comparison

The table uses a one-word minimum for body matching. “Candidates” means notes
for ATANT and source sessions for LoCoMo and LongMemEval oracle.

| Benchmark | Condition | At least one gold | Every gold | Mean gold recall | Mean candidates | Mean retained fraction |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ATANT | Tags | 88.28% | 75.04% | 80.72% | 2.143 | 34.17% |
| ATANT | Body | 91.17% | 74.93% | 81.55% | 2.010 | 32.15% |
| ATANT | Intersection | 84.09% | 69.26% | 75.38% | 1.774 | 28.37% |
| ATANT | **Union / two tier** | **95.26%** | **80.71%** | **86.89%** | 2.379 | 37.95% |
| ATANT | Adaptive, body when tags ≤ 1 | 94.28% | 79.35% | 85.73% | 2.283 | 36.57% |
| LoCoMo | Tags | 100.00% | 99.95% | 99.97% | 27.594 | 99.55% |
| LoCoMo | Body | 100.00% | 99.95% | 99.97% | 27.601 | 99.58% |
| LoCoMo | Intersection | 100.00% | 99.95% | 99.97% | 27.582 | 99.49% |
| LoCoMo | **Union / two tier** | **100.00%** | **99.95%** | **99.97%** | 27.612 | 99.64% |
| LoCoMo | Adaptive, body when tags ≤ 1 | 100.00% | 99.95% | 99.97% | 27.594 | 99.55% |
| LongMemEval oracle | Tags | 99.60% | 97.00% | 98.49% | 1.866 | 98.49% |
| LongMemEval oracle | Body | 100.00% | 98.80% | 99.51% | 1.884 | 99.51% |
| LongMemEval oracle | Intersection | 99.60% | 96.80% | 98.44% | 1.864 | 98.44% |
| LongMemEval oracle | **Union / two tier** | **100.00%** | **99.00%** | **99.56%** | 1.886 | 99.56% |
| LongMemEval oracle | Adaptive, body when tags ≤ 1 | 100.00% | 98.40% | 99.39% | 1.880 | 99.39% |

## What changed relative to tag-only filtering

On ATANT, the one-word body channel recovers at least one gold note for 128 of
the 215 tag-only misses. Because union never removes a tag candidate, it causes
zero at-least-one-gold regressions. The mean candidate set grows by only 0.236
notes, from 2.143 to 2.379.

Examples recovered through body text include:

- `What homework did my therapist assign?`
- `What am I allergic to?`
- `How long were my grandparents married?`
- `What is my dad's name?`
- `What is my partner's name?`

The body channel also recovers both remaining LongMemEval oracle tag misses:
the photography-accessories query and the show-or-movie recommendation query.

LoCoMo does not improve because tag-only matching already retains nearly every
session. Candidate fusion cannot make a union smaller than its tag channel.
Body-only matching with a two-word threshold retains 70.59% of sessions and
reaches at least one gold session for 97.32% of queries, but that coverage loss
is too large for the shared high-recall filter.

## Body-overlap threshold

Requiring more matching query words makes body filtering much smaller, but it
also removes many valid candidates.

| Benchmark | Body threshold | Body-only any gold | Body-only mean candidates | Union any gold | Union mean candidates |
| --- | ---: | ---: | ---: | ---: | ---: |
| ATANT | 1 | 91.17% | 2.010 | 95.26% | 2.379 |
| ATANT | 2 | 46.98% | 0.678 | 89.65% | 2.180 |
| ATANT | 3 | 14.22% | 0.179 | 88.56% | 2.157 |
| LoCoMo | 1 | 100.00% | 27.601 | 100.00% | 27.612 |
| LoCoMo | 2 | 97.32% | 19.613 | 100.00% | 27.596 |
| LoCoMo | 3 | 87.47% | 10.477 | 100.00% | 27.594 |
| LongMemEval oracle | 1 | 100.00% | 1.884 | 100.00% | 1.886 |
| LongMemEval oracle | 2 | 97.80% | 1.778 | 100.00% | 1.878 |
| LongMemEval oracle | 3 | 90.80% | 1.578 | 100.00% | 1.874 |

The one-word condition is the useful recall channel. Higher thresholds save
few candidates after union because the tag channel still contributes its full
candidate set.

## Adaptive fallback

On ATANT, adding body candidates only when the tag channel returns at most one
candidate reaches 94.28% at-least-one coverage with 2.283 candidates on
average. Raising the trigger to three tag candidates reaches 95.15% with 2.348
candidates. The full union reaches 95.26% with 2.379 candidates. The adaptive
rules therefore save very little while leaving 2 to 18 additional tag-only
misses unrecovered.

For LoCoMo, fallback almost never activates because the broad tag matcher
usually returns many sessions. It does not address LoCoMo's lack of filtering.

## 5W facet expansion

The 5W experiment starts from the one-word two-tier union and then adds units
whose tag prefix matches the question category. For example, `Who is my
partner?` can fall back to notes with `#who:` tags even when neither `partner`
nor a synonym occurs in the tag path or body.

| Benchmark | 5W policy | At least one gold | Every gold | Mean gold recall | Mean candidates | Mean retained fraction | Any-gold gains |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ATANT | No 5W expansion | 95.26% | 80.71% | 86.89% | 2.379 | 37.95% | — |
| ATANT | **Expand only if empty** | **97.98%** | **83.27%** | **89.57%** | **2.490** | **39.87%** | **50** |
| ATANT | Expand if candidates ≤ 1 | 99.18% | 90.25% | 95.17% | 3.389 | 54.56% | 72 |
| ATANT | Always expand | 99.62% | 95.80% | 98.27% | 4.295 | 68.04% | 80 |
| LoCoMo | No 5W expansion | 100.00% | 99.95% | 99.97% | 27.612 | 99.64% | — |
| LoCoMo | Expand only if empty | 100.00% | 99.95% | 99.97% | 27.612 | 99.64% | 0 |
| LongMemEval oracle | No 5W expansion | 100.00% | 99.00% | 99.56% | 1.886 | 99.56% | — |
| LongMemEval oracle | Expand only if empty | 100.00% | 99.00% | 99.56% | 1.886 | 99.56% | 0 |

The empty-only rule activates for 55 ATANT queries, or 3.00% of evaluable
queries, and recovers 50 of them. It has no effect on LoCoMo or LongMemEval
oracle because their two-tier candidate sets are already nonempty.

Expanding when there is one candidate reaches 99.18%, but it activates for
40.16% of ATANT queries and raises the retained fraction by 16.61 points.
Always expanding retains 68.04% of ATANT notes. Those broader rules provide a
coverage ceiling, but they discard much of the filter's selectivity.

## Remaining misses

After empty-only 5W fallback, ATANT misses 37 of 1,835 evaluable queries. Five
still have no candidate: `Have I noticed any improvement?`, `Did I mention
A-?`, `Did I pass on the second try?`, `Did I mention HRT?`, and `Where did
the leftovers go?`. The first four do not state an explicit 5W word; the last
has no matching `#where:` tag in its gold evidence.

The other 32 queries already have one or more non-gold lexical candidates, so
an empty-only fallback deliberately does not activate. Examples include `Who
organized my surprise party?`, `Who is my therapist?`, and `Where do I live
in the US?`. Addressing those requires confidence-sensitive fallback, better
semantic scoring, or final ranking.

## Conclusion

Use the **one-word two-tier union with empty-only 5W fallback** as the
high-recall candidate source for the ranking experiment. It reaches 97.98% on
ATANT with a small candidate increase, while preserving tag, body, and facet
provenance as separate tiers for ranking.

This result does not solve LoCoMo filtering. The next ranking study must test
whether scores can place gold sessions near the top despite the broad
candidate set. Fixed candidate quotas are deferred to the filter-ranking
interaction study because applying a quota requires an ordering within each
tier.

### Frozen output of Experiment 3

The candidate generator passed to the ranking experiments is:

1. select every positive WordNet-expanded tag match as tier 1;
2. add every note-body match with at least one normalized shared query term,
   retaining tag-and-body matches in tier 1 and marking body-only matches as
   tier 2;
3. if the resulting candidate set is empty, infer the explicit 5W question
   facet and add units carrying that facet as tier 3; and
4. retain tag, body, and facet provenance for every candidate.

No within-tier ordering, score weighting, or candidate cutoff is fixed by this
experiment. Those decisions belong to the ranking experiment.
