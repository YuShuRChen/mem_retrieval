# Experiment 2: query-to-tag matching

> **Result status:** The checked-in numbers are historical Qwen3-small preliminary results. The paper result requires the independent Qwen3-small and Gemma rerun, includes only complete cases, and saves each model under its own output directory. See `../EXPERIMENTS.md` for the canonical command and metric definitions.


Report date: 2026-10-09

**Paired runner:** `query_to_tag_matching.py`

## What this experiment tests

This is the tag-filtering stage. Given a query, it compares normalization and
query-to-tag matching methods, follows every positively matching tag to its
notes or sessions, and measures whether annotated gold evidence survives. It
does not inspect note bodies and does not rank the candidate notes or sessions.

The primary result uses every positively matching tag. Fixed tag-count budgets
are retained as secondary diagnostics.

## How to run it

From the repository root, one command runs the normalization sweep, the
all-matching comparison, the secondary budget diagnostics, and the combined
report:

```bash
.venv/bin/python -m \
  src.evaluations.tag_graph.retrieval.experiments.query_to_tag_matching \
  --benchmark atant --benchmark locomo --benchmark longmemeval \
  --benchmark longmemeval_s_cleaned \
  --ingestion-model qwen3-small \
  --corpus-version main \
  --output-dir \
  artifacts/evaluation_results/reviewer_full/qwen3-small/query_to_tag_matching
```

For a quick interface check, add `--smoke` and use a temporary output
directory. To rebuild only the combined tables from existing sweep outputs,
add `--report-only`.

The output directory contains `summary.csv`, `summary.md`, `run.json`, the
compact miss table, and subdirectories for normalization, all-matching, and
budget-diagnostic raw outputs.

## Code organization

The benchmark-independent retrieval code used by this experiment lives under
`src/methods/tag_graph/retrieval/`:

- `features.py` converts indexed notes or sessions into body and tag features;
- `tag_candidates.py` builds hierarchical tag nodes and maps selected tags
  back to candidate notes or sessions; and
- `tag_matching.py` implements query normalization, tag-overlap filtering,
  path-level scoring, WordNet expansion, and hybrid tag selection.

The modules beside this report under
`src/evaluations/tag_graph/retrieval/experiments/` load benchmark data, map
annotations to gold units, run controlled sweeps, calculate metrics, and write
tables and figures. Gold annotations are never passed to the reusable
retrieval functions.

## One pipeline stage, two controlled sweeps

Both completed sweeps evaluate the same operation:

```text
query -> compare with tags -> select matching tags -> candidate notes/sessions
```

Sweep A changes how words are normalized while holding matching to simple
word overlap. Sweep B fixes the selected normalization and changes how tag
paths are represented, scored, and limited. Keeping separate raw runs makes
the ablations interpretable; this report treats them as one experiment.

A **sweep** means rerunning the same evaluation over a planned set of settings
while changing one family of choices. The primary result now uses every
positively matching tag. Fixed tag budgets are retained only as a secondary
diagnostic. A **tag budget** is the maximum number of ranked tag nodes selected
for a query; it is not a session limit or the final retrieval top-k.

## Why both “at least one” and “every” gold are reported

“At least one gold” asks whether the filter leaves any annotated evidence from
which an answer might still be produced. It is the first filtering ceiling.
“Every gold” asks whether all annotated evidence survives, which matters for
multi-source questions. The report highlights at-least-one coverage when
discussing basic reachability, but configuration selection must also consider
every-gold coverage and mean gold recall.

The evaluated data contain 481 ATANT queries, 331 LoCoMo queries, and 324
LongMemEval oracle queries with more than one annotated gold unit. This is why
the two coverage metrics can differ substantially.

## Sweep A: normalization

The main comparison is exact content words versus conservative plural and
progressive-verb normalization. “At least one” and “every” refer to gold notes
for ATANT and gold source sessions for the other benchmarks.

| Benchmark | Normalization | Evaluable queries | At least one gold | Every gold | Mean candidates |
| --- | --- | ---: | ---: | ---: | ---: |
| ATANT | Exact | 1,835 | 84.85% | 72.15% | 1.917 notes |
| ATANT | Morphological | 1,835 | **86.38%** | **73.68%** | 1.997 notes |
| LoCoMo | Exact | 1,979 | 100.00% | 99.95% | 27.558 sessions |
| LoCoMo | Morphological | 1,979 | 100.00% | 99.95% | 27.579 sessions |
| LongMemEval oracle | Exact | 500 | 97.80% | 92.00% | 1.782 sessions |
| LongMemEval oracle | Morphological | 500 | **99.00%** | **95.60%** | 1.850 sessions |

Morphology recovers useful matches for ATANT and LongMemEval oracle at a small
candidate cost. It does not solve filtering for LoCoMo: simple overlap reaches
almost every session because common query words occur throughout its tags.
The existing curated lexical families produce the same aggregate values as
the morphological condition.

## Sweep B: all positively matching tags

The primary Sweep B result removes the tag-count limit. It takes the union of
every note or session reached by a positive query-to-tag match.

| Matcher | Benchmark | At least one gold | Every gold | Mean gold recall | Mean candidates | Mean candidate fraction |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Normalized lexical leaf tags | ATANT | 86.27% | 73.57% | 78.88% | 1.990 notes | 31.65% |
| Normalized lexical leaf tags | LoCoMo | 100.00% | 99.95% | 99.97% | 27.579 sessions | 99.48% |
| Normalized lexical leaf tags | LongMemEval oracle | 98.60% | 94.80% | 96.94% | 1.836 sessions | 96.94% |
| **Lexical + bounded WordNet tags** | **ATANT** | **88.28%** | **75.04%** | **80.72%** | **2.143 notes** | **34.18%** |
| **Lexical + bounded WordNet tags** | **LoCoMo** | **100.00%** | **99.95%** | **99.97%** | **27.594 sessions** | **99.55%** |
| **Lexical + bounded WordNet tags** | **LongMemEval oracle** | **99.60%** | **97.00%** | **98.49%** | **1.866 sessions** | **98.49%** |

Using all matching tags eliminates tag-ordering and fixed-budget misses. It
also shows that LoCoMo and LongMemEval oracle are barely filtered under this
rule. ATANT still misses 11.72% of queries, which establishes that its main
problem is the match relation rather than truncation.

### Secondary budget diagnostic

This sweep holds the conservative comparison rules fixed. The table shows the
plain complete-leaf-path baseline, component scores added across path levels,
and the strongest shared current condition. The hybrid condition merges
literal and bounded WordNet-expanded tag rankings, favors specific tags, and
spreads the budget across hierarchy branches.

Each coverage cell is `at least one gold / every gold`.

| Budget | Condition | ATANT coverage | ATANT candidates | LoCoMo coverage | LoCoMo candidates | LongMemEval oracle coverage | Oracle candidates |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | Full leaf path | 86.10% / 73.02% | 1.92 | 89.59% / 80.24% | 5.89 | 98.60% / 87.20% | 1.73 |
| 10 | Add path levels | 86.05% / 72.86% | 1.91 | 89.89% / **81.00%** | **5.85** | 98.20% / 88.00% | 1.74 |
| 10 | **Literal + WordNet hybrid, specific and diverse** | **88.17% / 74.22%** | 2.07 | **90.10%** / 80.65% | 6.09 | **99.60% / 90.00%** | 1.78 |
| 20 | Full leaf path | 86.27% / 73.51% | 1.98 | 94.29% / 86.05% | 9.99 | 98.60% / 92.60% | 1.80 |
| 20 | Add path levels | 86.10% / 73.35% | 1.98 | **95.20% / 87.42%** | **9.82** | 98.20% / 92.60% | 1.80 |
| 20 | **Literal + WordNet hybrid, specific and diverse** | **88.28% / 74.93%** | 2.13 | 95.15% / 87.37% | 10.49 | **99.60% / 94.80%** | 1.84 |

At 10 tags, the hybrid has the strongest equally weighted mean
at-least-one-gold coverage across the three benchmarks: 92.62%. At 20 tags it
reaches 94.34%. It uses one algorithm and one budget across benchmarks.

For LoCoMo, selection is the key improvement. The simple normalized overlap
from Sweep A retains 27.58 sessions on average. The hybrid retains 6.09 at a
10-tag budget, about 78% fewer, while reaching at least one gold session for
90.10% of evaluable queries. At 20 tags it retains 10.49 sessions and reaches
at least one gold session for 95.15%.

## Semantic scope

The completed semantic condition is bounded WordNet synonym expansion. It can
connect examples such as `partner` and `spouse`, but it is not general
meaning-based similarity. Whole-path and per-level dense semantic comparisons
remain to be added with a pinned embedding model and revision. The current
Experiment 2 results should therefore be described as complete lexical and
dictionary-synonym ablations, with the dense semantic conditions pending.

## Comparison with the Experiment 1 ceiling

Experiment 1 establishes that the answer evidence or every recoverable valid
gold session is present in the indexed corpus for all three benchmarks. The
filtering goal is therefore to remain close to a 100% available-evidence
ceiling while removing unrelated notes or sessions.

| Benchmark | Experiment 1 available-evidence ceiling | All lexical + WordNet matches | Gap from ceiling |
| --- | ---: | ---: | ---: |
| ATANT | 100.00% | 88.28% | 11.72 points |
| LoCoMo | 100.00% of evaluable valid evidence | 100.00% | 0.00 points |
| LongMemEval oracle | 100.00% | 99.60% | 0.40 points |

This all-matching condition is the primary Experiment 2 comparison. Budgeted
rows remain useful for understanding the tradeoff but do not define the
filter used in the headline result.

## Current conclusion

Use morphological normalization as the shared deterministic preprocessing and
use all positively matching tags for the current Experiment 2 filter. Complete
the general semantic query-to-tag comparisons and judge each method primarily
by its gap from the Experiment 1 ceiling. Candidate reduction is secondary
among methods with similarly high gold survival.

Tag-only lexical and WordNet matching currently leaves an 11.72-point gap on
ATANT. Dense semantic tag matching may close part of it. A later
candidate-fusion experiment will still need a body-text fallback for evidence
whose tags do not express the query relation.

## Miss analysis with all lexical + WordNet matching tags

“No gold” means that none of the annotated units survives. “Partial gold”
means that at least one survives but one or more other annotated units do not.
The two columns are disjoint.

| Benchmark | Evaluable queries | No gold | Partial gold | No candidates at all |
| --- | ---: | ---: | ---: | ---: |
| ATANT | 1,835 | 215 | 243 | 149 |
| LoCoMo | 1,979 | 0 | 1 | 0 |
| LongMemEval oracle | 500 | 2 | 13 | 2 |

### ATANT

The 215 no-gold queries remain even when every positive WordNet-expanded match
is used. For 149, the query produces no tag candidate anywhere in the case.
The other 66 match tags on non-gold notes but never reach an answer-bearing
note.

The common cause is a vocabulary or reference gap between a short question
and concrete generated tags:

- `Who is my partner?` can have gold tags about `pregnancy`, `marriage`, and a
  named person without a `partner` or `spouse` tag.
- `What injury did I sustain?` can have gold tags such as `neck_pain` and
  `whiplash_accident`; the bounded WordNet expansion does not connect the
  generic word `injury` to those phrases.
- Stress questions such as `Where is she from?` omit the named entity needed
  to select the correct note. Tag matching alone does not resolve the pronoun
  from preceding context.

The core split has 15 misses out of 304 queries, or 95.07% at-least-one
coverage. The four stress splits account for the other 200 misses and obtain
roughly 86% to 88% coverage. That stress composition is the main reason the
combined ATANT result is only 88.28%.

ATANT also contains many multi-note annotations: 481 queries have two to seven
gold notes. With all matching tags, 1,620 queries retain at least one gold
note, while 1,377 retain every gold note. The latter is intentionally much
stricter and can require retaining several repeated mentions of an answer.

### LoCoMo

Every LoCoMo query produces candidates, and all 1,979 evaluable queries retain
at least one gold session when every positive tag is used. One multi-source
query retains some but not every annotated gold session.

For example, `When did Melanie go camping in July?` matches many tags about
Melanie and camping. The gold session contains `family_camping` and
`two_weekends_ago`, but enough other matching camping tags rank ahead that the
gold session appears only with a larger budget.

The earlier budget misses were caused by repeated person names, broad wording,
and spelling variation producing many competing tags. For `What fields would
Caroline be likely to pursue in her educaton?`, the misspelled `educaton` is
unavailable as evidence and `Caroline` matches many sessions. Using all
positive matches reaches the relevant session, but retains 27.59 of the
roughly 27.72 available sessions on average. It therefore preserves coverage
by performing almost no filtering.

### LongMemEval oracle

Only two queries reach no gold session, and both produce zero candidates:

- `Can you suggest some accessories that would complement my current
  photography setup?` has concrete gold tags about flashes, batteries, lenses,
  tripods, and camera bags, but no tag matching the generic wording
  `accessories` or `photography setup`.
- `Can you recommend a show or movie for me to watch tonight?` has gold tags
  about comedy specials and storytelling, but the current lexical and WordNet
  matcher does not connect `show or movie` to those tags.

These are clear targets for dense semantic matching or body-text fallback.
LongMemEval oracle already supplies a small oracle-selected context, so its
99.60% at-least-one result should be read as evidence preservation rather than
full-history filtering performance.

## Source artifacts

The combined `summary.csv` contains 297 benchmark-level rows: 18 normalization
rows, 270 tag-budget diagnostic rows, and 9 all-matching rows. `run.json`
records the paths and hashes of all complete source runs.

Raw per-query artifacts produced by the public runner are stored in:

- `normalization/` for the normalization sweep;
- `budget_diagnostics/` for the representation, scoring, semantic-alias, and
  tag-budget diagnostic sweep; and
- `all_matching/` for the primary unbounded lexical and WordNet comparison.

`hybrid_budget20_any_gold_misses.csv` is the compact list of all 313 no-gold
queries discussed in the miss analysis, including whether each has zero tag
candidates, is recovered at 50 tags, or remains missed at 50 tags.

Rebuild only the combined report with:

```bash
.venv/bin/python -m \
  src.evaluations.tag_graph.retrieval.experiments.query_to_tag_matching \
  --report-only
```
