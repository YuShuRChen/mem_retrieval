# Experiment 10: failure and recovery analysis

Report date: 2026-10-13

**Runner:** `failure_analysis.py`

**Status:** Complete for the held-out LoCoMo queries from the selected
Experiment 7 pipeline.

## Question

Why do the remaining LoCoMo queries fail to place an exact annotated gold note
inside the 2,048-token context?

Experiment 7 selected all indexed notes, the Experiment 6 semantic hybrid with
a 5% localized graph contribution, and flat score-order packing. It covers at
least one exact-source note for 799 of 893 held-out evaluable LoCoMo queries.
This experiment diagnoses the other 94 queries without changing their scores
or selecting new retrieval rules from the held-out failures.

## How to run

From the repository root:

```bash
.venv/bin/python -m \
  src.evaluations.tag_graph.retrieval.experiments.failure_analysis \
  --corpus-version relation_hierarchy_v1 \
  --output-dir \
  artifacts/evaluation_results/relation_hierarchy_v1/experiments/failure_analysis
```

The runner reads Experiment 7's saved `per_query.csv`, rebuilds only the 94
missed queries' component scores, and verifies that every reproduced
first-gold rank exactly equals the saved Experiment 7 rank. It writes
`per_miss.csv`, `summary.csv`, `question_types.csv`, `summary.md`, and
`run.json`.

For each miss, `per_miss.csv` records the query, gold notes and sessions,
first-gold rank, recovery at 4,096 tokens, lexical overlap, note size, temporal
and question-only flags, separate semantic and deterministic ranks, the graph
rank, and the graph's change to the final rank.

## Main result

| Result at 2,048 proxy tokens | Queries | Share of 94 misses |
| --- | ---: | ---: |
| Recovered by increasing the budget to 4,096 | 35 | 37.23% |
| Still absent at 4,096 | 59 | 62.77% |
| A single gold note exceeds 2,048 tokens | 0 | 0.00% |

All 94 queries have their annotated source notes in the indexed corpus, and
the selected condition starts with all indexed notes. These misses therefore
come from ordering and context packing. Candidate filtering and missing
ingestion output do not explain them.

The gold notes are also small: the mean shortest-gold-note length is 116 proxy
tokens, and no gold note among the misses exceeds 238 tokens. A note fails to
fit because too many higher-ranked notes consume the budget first.

## How deep are the missed notes?

| First exact gold-note rank | Misses | Share |
| --- | ---: | ---: |
| 1–20 | 2 | 2.13% |
| 21–50 | 42 | 44.68% |
| 51–100 | 26 | 27.66% |
| 101 or lower | 24 | 25.53% |

Ninety-two of the 94 misses place their first exact gold note below rank 20,
and 50 place it below rank 50. A larger context recovers the nearer misses,
but it cannot solve the 59 that remain absent at 4,096 tokens. Ranking quality
is the main remaining retrieval gap.

## Question-type concentration

The LoCoMo source stores numeric question types. This report retains those
labels instead of assigning names that are not present in the local benchmark
record.

| Type | Evaluable queries | Misses | Miss rate | Mean first-gold rank among misses |
| --- | ---: | ---: | ---: | ---: |
| 1 | 143 | 22 | 15.38% | 69.4 |
| 2 | 155 | 14 | 9.03% | 79.1 |
| 3 | 37 | 12 | **32.43%** | 103.2 |
| 4 | 360 | 27 | 7.50% | 84.2 |
| 5 | 198 | 19 | 9.60% | 74.8 |

Type 3 is the clearest subgroup gap: it is small, but nearly one third of its
queries miss and its missed gold evidence is deepest on average. Type 1 is the
next largest miss rate. The raw miss count alone would hide this because Type
4 has more misses but a much larger denominator.

## What the component scores show

| Diagnostic among the 94 misses | Queries | Share |
| --- | ---: | ---: |
| Semantic first gold below rank 20 | 75 | 79.79% |
| Deterministic first gold below rank 20 | 85 | 90.43% |
| Graph first gold below rank 20 | 73 | 77.66% |
| Graph assigns a positive score to a gold note | 38 | 40.43% |
| Graph improves the final first-gold rank | 23 | 24.47% |
| Graph worsens the final first-gold rank | 46 | 48.94% |
| Zero query-to-gold lexical overlap | 5 | 5.32% |
| Multiple annotated gold notes | 34 | 36.17% |
| Multiple annotated gold sessions | 26 | 27.66% |
| Temporal query | 10 | 10.64% |
| Question-only gold notes | 0 | 0.00% |

The semantic and deterministic channels both rank most missed evidence poorly.
Only five misses have no normalized word overlap at all, so the problem is
broader than completely different wording: repeated people and topics create
plausible distractors, while the precise relation needed by the question is
not strong enough in the current score.

The graph reaches a gold note in 38 misses and improves 23 final ranks, but its
coverage is sparse and its correction is not consistently directed on this
residual set. The 23-improved and 46-worsened counts are conditional on the
queries that still fail after graph fusion; they do not contradict Experiment
6's net held-out improvement across all LoCoMo queries.

Multi-note evidence contributes to the difficulty, but it is not the whole
problem. Sixty of the misses have exactly one annotated gold note. No miss is
caused by the ingestion producing only a stored question instead of an answer.

## Examples

- `conv-50_q59`, “Which events in Dave's life inspired him to take up auto
  engineering?”, has four gold notes across three sessions. The graph moves
  the first gold from rank 25 to 15, and the note appears at 4,096 tokens.
- `conv-26_q20`, “What do Melanie's kids like?”, has a semantic gold rank of
  1 but a final gold rank of 26 after the other score components and session
  prior. It is recovered at 4,096 tokens. This is a useful case for auditing
  score fusion rather than adding another retrieval channel.
- `conv-50_q120`, “What does working on cars represent for Dave?”, has a
  semantic gold rank of 5 and graph gold rank of 10, but its final rank is 37
  and it remains outside 4,096 tokens. The gold signal exists, but the current
  fusion does not preserve it.
- `conv-50_q71`, “When did Calvin attend a gala in Boston?”, has its first
  gold note at ranks 342, 377, and 550 in the semantic, deterministic, and
  graph components. It is a deep ranking failure that a larger context alone
  cannot fix.
- `conv-26_q5`, “What is Caroline's identity?”, places its only gold note at
  final rank 293 despite nonzero word overlap. Its wording is broad enough that
  many Caroline notes are competitive.

## Interpretation and next use

The immediate retrieval target should be the ranking stage. Simply increasing
the context to 4,096 tokens gains 35 queries and reaches 93.39% LoCoMo
coverage, but 59 misses remain. Reingestion is not the first remedy for this
set because every annotated source note exists and none is too large or
question-only.

The most focused next ranking comparison is a note-level reranker applied to a
bounded top candidate list, with saved per-query latency. It should test
whether pairwise query-note scoring can preserve cases where either semantic
or graph evidence already ranks the gold note highly, and whether explicit
relation or multi-note features help Type 3. The downstream answer experiment
should retain both 2,048 and 4,096 budgets so it can determine how many strict
exact-source misses are still answerable from equivalent retrieved notes.
