# Experiment 6: note-level graph ranking methods

> **Result status:** The runner is corrected and smoke-tested against the
> frozen Experiment 3 note candidates and corrected Experiment 5 selection.
> The checked-in result tables below used the superseded session filter and
> 2,048-token objective, so they are historical diagnostics. A new full result
> has not been run yet.


Report date: 2026-10-19

**Runner:** `ranking_methods.py`

**Required rerun:** All four Qwen3-small benchmarks must be rerun because the
candidate input and selection objective changed. Gemma then uses its own
corrected Experiment 5 selection and graph sweep. The earlier synthetic
session experiment is preserved in `ranking_methods_session.py` and
`ranking_methods_session.md` as a historical diagnostic.

## Question

Does information from the TagGraph improve the individual-note ranking chosen
in Experiment 5, and which graph relations provide useful evidence?

Experiment 6 keeps the exact Experiment 3 note candidate set fixed. It
reproduces the corrected Experiment 5 note score, computes graph scores
without looking at gold annotations, and tests graph-only ranking, weighted
fusion, and reciprocal-rank fusion at the same note cutoffs and token budgets.
Development selection first preserves every-gold reachability, then minimizes
the mean rank of the final gold note. Every@4, Every@8, and Every@12 are the
main tie breakers. These exact-evidence selection fields cover LoCoMo and the
two LongMemEval variants. ATANT remains a separately reported answer-marker
Hit@k benchmark because it does not identify source turns.

## Graph used in this experiment

Each ingested case already contains a graph with:

- ontology edges between parent and child tag paths;
- tag-to-topic and topic-to-note edges;
- alias-to-canonical tag resolution;
- similarity edges between topics that share several 5W tags; and
- note order used as temporal edges by adaptive diffusion.

The localized ranker first maps query words or aliases to graph tags. Direct
tag matches have weight 1.0, descendant propagation 0.5, ancestor propagation
0.2, and sibling propagation 0.2. It combines this with note-text overlap and,
for relevant configurations, recency and IDF.

The adaptive method is a static personalized PageRank-style random walk for
one query. It does not learn from earlier retrieval outcomes. Chronological
graph growth and feedback remain Experiment 8.

## Conditions

The sweep contains 73 configurations:

- the frozen `combined_neural50_hybrid_50` Experiment 5 baseline;
- localized graph scoring, TF-IDF, no-recency, and no-sibling variants;
- token IDF, complete-tag IDF, branch caps, and full specificity;
- controlled relation ablations for direct tags only, direct plus ancestors,
  and direct plus descendants;
- adaptive diffusion;
- each graph score by itself;
- 5%, 10%, 25%, and 50% graph-score mixtures with Experiment 5; and
- reciprocal-rank fusion with each graph ranking.

Development selection uses the same ordered objective as corrected Experiment
5: every-gold candidate reachability, lowest macro mean final-gold rank,
lowest multi-gold mean final-gold rank, and then Every@4, Every@8, Every@12,
and gold-note concentration. MRR and token-budget coverage remain secondary
diagnostics.

## How to run

From the repository root:

```bash
.venv/bin/python -m \
  src.evaluations.tag_graph.retrieval.experiments.ranking_methods \
  --benchmark atant --benchmark locomo --benchmark longmemeval \
  --benchmark longmemeval_s_cleaned \
  --ingestion-model qwen3-small \
  --corpus-version main \
  --corpus-root data/four_pass_ingestion/relation_hierarchy_v1 \
  --experiment5-selection \
  artifacts/evaluation_results/reviewer_full/qwen3-small/ranking/selected.json \
  --candidate-results \
  artifacts/evaluation_results/reviewer_full/qwen3-small/tag_text_fusion/every/channel_candidates.csv \
  --candidate-condition tags_gated_facet \
  --output-dir \
  artifacts/evaluation_results/reviewer_full/qwen3-small/ranking_methods
```

The command uses the same local MiniLM cache documented in Experiment 5. It
writes `summary.csv`, `per_query.csv`, `selected_per_query.csv`,
`development_selection.csv`, `graph_diagnostics.csv`, `selected.json`,
`run.json`, and a generated `summary.md`.

## Historical development selection — superseded

The remaining tables were produced before the frozen-note and final-gold-rank
corrections. They may guide which graph variants to retain, but they cannot be
reported as the current Experiment 6 result.

| Configuration | 2,048-token coverage | 2,048-token recall | Note MRR@20 | Hit@5 |
| --- | ---: | ---: | ---: | ---: |
| **Experiment 5 + 5% localized graph, no siblings** | **96.55%** | **69.25%** | 0.8182 | 90.44% |
| Experiment 5 + 5% direct and descendant graph | **96.55%** | **69.25%** | 0.8182 | 90.44% |
| Experiment 5 + 10% adaptive diffusion | 96.52% | 69.20% | **0.8221** | **90.84%** |
| Experiment 5 + 5% localized baseline | 96.39% | 69.13% | 0.8186 | 90.28% |
| Experiment 5 + 5% adaptive diffusion | 96.39% | 69.11% | 0.8207 | 90.75% |
| Experiment 5 baseline | 96.33% | 69.05% | 0.8163 | 90.56% |

The no-sibling and direct-plus-descendant variants tie on the first two
selection metrics. The no-sibling condition wins the next tie-breaker by
0.000011 MRR. This near equality is useful evidence: descendant propagation
provides the useful hierarchy expansion, while ancestor propagation changes
almost nothing at this weight.

## Held-out result

### Development-selected graph fusion

| Benchmark | Ranker | MRR@20 | Hit@5 | Hit@20 | Hit at 2,048 tokens | Hit at 4,096 tokens |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ATANT | Experiment 5 | **0.9116** | 97.86% | 97.93% | 97.93% | 97.93% |
| ATANT | + 5% graph | 0.9071 | 97.86% | 97.93% | 97.93% | 97.93% |
| LoCoMo | Experiment 5 | **0.5481** | 74.58% | 89.14% | 88.91% | 93.17% |
| LoCoMo | **+ 5% graph** | 0.5476 | **74.80%** | 89.14% | **89.47%** | **93.39%** |
| LongMemEval oracle | Experiment 5 | 1.0000 | 100.00% | 100.00% | 100.00% | 100.00% |
| LongMemEval oracle | + 5% graph | 1.0000 | 100.00% | 100.00% | 100.00% | 100.00% |

Macro 2,048-token coverage rises from 95.62% to **95.80%**. Across all held-out
queries, coverage rises from 95.04% to **95.24%**. The gain is small but was
selected on development data and remains positive on held-out data.

The graph fusion does not improve MRR. It moves useful notes into the larger
set that fits the context budget, which matches the experiment's selection
objective.

### Paired LoCoMo changes

| Measurement | Queries gained | Queries lost | Net |
| --- | ---: | ---: | ---: |
| Hit@5 | 17 | 15 | +2 |
| Hit@20 | 3 | 3 | 0 |
| 512-token coverage | 18 | 13 | +5 |
| 1,024-token coverage | 11 | 9 | +2 |
| 2,048-token coverage | 6 | 1 | **+5** |
| 4,096-token coverage | 5 | 3 | **+2** |

The six 2,048-token recoveries include one Type 1, one Type 3, two Type 4, and
two Type 5 questions. The one regression is Type 4. ATANT is unchanged at
1,024 tokens and above, although its MRR falls by 0.0045 and one query loses
gold evidence at the 512-token budget.

## Which graph relations help?

### Graph-only LoCoMo ranking

All localized relation rows use identical lexical and recency components. Only
the allowed ontology relations change.

| Graph score | MRR@20 | Hit@5 | Hit at 2,048 tokens | Hit at 4,096 tokens |
| --- | ---: | ---: | ---: | ---: |
| Direct tags only | 0.2256 | 36.17% | 57.89% | 67.30% |
| Direct plus ancestors | 0.2261 | 36.39% | 57.67% | 67.08% |
| Direct plus descendants | 0.2763 | **42.33%** | 65.85% | **75.48%** |
| Direct, ancestors, and descendants | 0.2756 | 42.11% | **65.96%** | **75.48%** |
| Full localized graph with siblings | 0.2145 | 32.92% | 49.50% | 61.81% |
| Adaptive diffusion | **0.4056** | **57.45%** | **77.49%** | **83.99%** |

Descendant propagation produces the clear localized-graph gain. Ancestors add
no measurable coverage beyond direct matching. Sibling propagation is harmful:
it spreads relevance to notes that share a parent but are not about the query.
This confirms the graph hierarchy is contributing, while also showing that
unrestricted propagation introduces noise.

At the selected 5% mixture, direct matching reaches 89.36% LoCoMo coverage at
2,048 tokens. Adding descendants raises it to 89.47%; adding ancestors does
not raise it further. Most of the five-query net gain comes from direct graph
evidence, with descendant paths accounting for the final additional recovery.

## Weight and method behavior

| LoCoMo condition | MRR@20 | Hit@5 | 2,048-token coverage | 4,096-token coverage |
| --- | ---: | ---: | ---: | ---: |
| Experiment 5 baseline | 0.5481 | 74.58% | 88.91% | 93.17% |
| + 5% no-sibling graph | 0.5476 | 74.80% | **89.47%** | **93.39%** |
| + 10% no-sibling graph | **0.5513** | 74.36% | 89.03% | 93.17% |
| + 25% no-sibling graph | 0.5219 | 70.44% | 87.57% | 92.61% |
| + 50% no-sibling graph | 0.4155 | 59.91% | 82.64% | 89.92% |
| 5% adaptive diffusion | 0.5493 | 74.92% | 89.59% | 93.28% |
| 10% adaptive diffusion | 0.5507 | **75.59%** | 89.25% | 92.95% |

Small graph weights help. Larger graph weights allow the much weaker graph-only
ranking to overwhelm the stronger semantic baseline. Adaptive diffusion gives
the best descriptive held-out 2,048-token LoCoMo coverage, 89.59%, but it was
not selected on development and is much slower.

## Runtime

Mean held-out LoCoMo time per query:

| Component | Time |
| --- | ---: |
| Experiment 5 shared filtering and scoring | 217.5 ms |
| Selected no-sibling graph score | +26.8 ms |
| Adaptive diffusion graph score | +126.3 ms |
| Final weighted ordering | less than 1 ms |

The selected graph adds about 12% to the current LoCoMo query time. Adaptive
diffusion adds about 58%. Both implementations could cache more case-level
structure, but the selected localized graph already has the better
quality-latency tradeoff.

## Interpretation

Graph information helps, but it is a correction signal rather than the main
ranker. A 5% contribution from direct and descendant tag paths recovers a net
five LoCoMo queries at 2,048 tokens without changing ATANT or LongMemEval
coverage at that budget. Ancestor propagation is neutral, sibling propagation
is harmful, and graph-only ranking remains far below the semantic hybrid.

The result raises LoCoMo from 88.91% to 89.47% at 2,048 tokens and from 93.17%
to 93.39% at 4,096 tokens. It therefore does not close the remaining gap to
95% LoCoMo coverage. Experiment 7 should test whether the graph bonus works
better with different filtering and context packing. Experiment 8 should then
test the separate chronological adaptation idea, where graph weights change
from simulated retrieval outcomes over time.
