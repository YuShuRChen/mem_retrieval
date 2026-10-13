# Experiment 4: tag hierarchy expansion

> **Result status:** The checked-in numbers are historical Qwen3-small preliminary results. The paper result requires the independent Qwen3-small and Gemma rerun, includes only complete cases, and saves each model under its own output directory. See `../EXPERIMENTS.md` for the canonical command and metric definitions.


Report date: 2026-10-10

**Paired runner:** `hierarchy_expansion.py`

**Historical result coverage:** The checked-in tables cover Qwen3-small ATANT,
LoCoMo, and LongMemEval oracle. The current paper rerun also includes every
completed LongMemEval-S-cleaned case for each ingestion model.

## Research question

After the frozen Experiment 3 filter finds tags and candidate units, can nearby
tags in the hierarchy recover additional gold evidence without making the
candidate set too broad?

This remains a filtering experiment. It measures candidate membership before
ranking.

## Starting point

Every condition starts from Experiment 3's selected rule:

1. Find every positively matching tag with the WordNet-expanded matcher.
2. Add notes or sessions with at least one normalized query-word match in the
   note body.
3. If that union is empty, add candidates carrying the query's inferred 5W
   facet.

The hierarchy seed is every positively matched complete tag path that has at
least one unit directly attached to it. Expansion uses only the tag tree and
candidate IDs. Gold labels are consulted after the candidate set is complete.

For example, suppose a query matches `what:event/surprise_party`, but the gold
note is attached to `what:event/party_organizer`. Sibling expansion moves to the
shared parent `what:event`, then adds units attached below its other immediate
children. The original candidates remain in the set.

## Conditions

| Condition | What it adds |
| --- | --- |
| None | Frozen Experiment 3 candidates only |
| Parent exact, 1 hop | Units attached directly to the immediate parent tag |
| Parent exact, up to 2 hops | Units attached directly to the parent or grandparent tag |
| Siblings, 1 hop | Units below other immediate children of the matched tag's parent |
| Parent subtree, 1 hop | Every unit below the immediate parent; this includes the matched branch and its siblings |
| Parent subtree, 2 hops | Every unit below the grandparent |
| Descendants | Units attached below a matched complete tag |
| Parent subtree, cap 3 | One-hop parent-subtree expansion only when that parent contains at most three units |
| Parent subtree if base ≤ 1 | One-hop parent-subtree expansion only when the frozen filter found at most one candidate |

`parent_subtree_h1` and `siblings_h1` are expected to be almost identical
because the matched branch is usually already present in the frozen candidate
set. Their small difference comes from units attached directly to the parent.

## How to run it

From the repository root:

```bash
.venv/bin/python -m \
  src.evaluations.tag_graph.retrieval.experiments.hierarchy_expansion \
  --benchmark atant --benchmark locomo --benchmark longmemeval \
  --benchmark longmemeval_s_cleaned \
  --ingestion-model qwen3-small \
  --corpus-version main \
  --output-dir \
  artifacts/evaluation_results/reviewer_full/qwen3-small/hierarchy_expansion
```

Add `--smoke` for one case and at most five queries per benchmark condition.
Use repeated `--condition` arguments to run selected named conditions.

The output directory contains:

- `summary.csv` and `summary.md` with every aggregate condition;
- `per_query.csv` with compact query-level metrics;
- `queries.csv` with query text and gold annotations stored once per query;
- `hierarchy_candidates.csv` with conditions that actually added candidate
  IDs;
- `paired_changes.csv` with every gold-coverage change relative to the frozen
  filter;
- `run.json` with corpus identities and implementation hashes; and
- `figures/coverage_vs_candidate_fraction.svg`.

## Results

The table focuses on the baseline and the three useful breadth controls.
“Any gold” means at least one gold unit survives. “Every gold” means all
annotated gold units survive.

| Benchmark | Condition | Any gold | Every gold | Mean gold recall | Mean candidates | Mean retained fraction | Any-gold gains |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ATANT | None | 97.98% | 83.27% | 89.57% | 2.490 | 39.87% | — |
| ATANT | Siblings, 1 hop | **98.26%** | **84.80%** | **90.56%** | 2.792 | 44.58% | 5 |
| ATANT | Parent subtree, cap 3 | 98.20% | 84.36% | 90.26% | 2.674 | 42.78% | 4 |
| ATANT | Parent subtree if base ≤ 1 | 98.15% | 83.65% | 89.88% | 2.569 | 41.18% | 3 |
| LoCoMo | None | 100.00% | 99.95% | 99.97% | 27.612 | 99.64% | — |
| LoCoMo | Siblings, 1 hop | 100.00% | 100.00% | 100.00% | 27.703 | 100.00% | 0 |
| LoCoMo | Parent subtree, cap 3 | 100.00% | 99.95% | 99.97% | 27.616 | 99.65% | 0 |
| LoCoMo | Parent subtree if base ≤ 1 | 100.00% | 99.95% | 99.97% | 27.642 | 99.73% | 0 |
| LongMemEval oracle | None | 100.00% | 99.00% | 99.56% | 1.886 | 99.56% | — |
| LongMemEval oracle | Siblings, 1 hop | 100.00% | 99.80% | 99.90% | 1.894 | 99.90% | 0 |
| LongMemEval oracle | Parent subtree, cap 3 | 100.00% | 99.60% | 99.86% | 1.892 | 99.86% | 0 |
| LongMemEval oracle | Parent subtree if base ≤ 1 | 100.00% | 99.60% | 99.86% | 1.892 | 99.86% | 0 |

## Interpretation

Hierarchy expansion provides a small, real ATANT recovery. One-hop sibling
expansion recovers at least one gold note for 5 of the 37 remaining baseline
misses and improves every-gold survival for 28 queries. The mean cost is 0.302
additional notes per query, or a 4.71 percentage-point increase in retained
fraction.

The cap-three rule retains four of those five any-gold recoveries with 0.184
additional notes per query. The base-count gate is narrower, but it recovers
only three misses. These gates measure different things: the cap controls the
breadth of each related tag branch, while the base-count gate expands only
when the current query has very few candidates.

Examples recovered by one-hop sibling expansion include:

- `Who organized my surprise party?`
- `What is the venue for the party?`
- `Where do I live in the US?`
- `Who owned the house before us?`
- `Did Tallulah fire us?`

Parent-exact and descendant expansion do not improve gold coverage. Their
units are usually already present because the frozen tag matcher returns all
positive tag nodes with their descendant units. Two-hop parent-subtree
expansion raises ATANT every-gold survival to 85.29%, but it recovers only two
any-gold misses and grows the mean candidate set to 3.126, so it is less useful
than one-hop siblings for the next stage.

LoCoMo and LongMemEval oracle show no any-gold gain because the baseline is
already at 100%. Sibling expansion fills LoCoMo's single partial-gold case, but
it also makes the mean retained fraction effectively 100%, leaving no useful
filtering. LongMemEval oracle gains four every-gold cases at a negligible
absolute candidate cost because its oracle cases contain about two sessions.

## Decision for the next stage

Keep one-hop sibling expansion and the cap-three variant available as separate
candidate sources with hierarchy provenance. Do not make either the sole
filtering rule yet. The ranking experiment can assign these added candidates a
lower prior than direct tag and body matches.

The result does not settle the value of hierarchy expansion for larger noisy
corpora. LongMemEval-S-cleaned is the most informative pending test because its
cases contain many more sessions and the current three benchmarks either have
small candidate pools or already retain nearly all sessions.
