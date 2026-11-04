# Experiment 7: filtering, ranking, and context packing

> **Result status:** This is a historical Qwen3-small preliminary study retained for provenance. It is deferred to follow-up work and is not part of the current paper reviewer run.


Report date: 2026-10-13

**Runner:** `filter_rank_interaction.py`

**Status:** Complete on the frozen `relation_hierarchy_v1` Qwen3-small ATANT,
LoCoMo, and LongMemEval-oracle corpora.

## Question

Which combination of candidate filtering, note ranking, and context packing
places exact supporting notes inside a fixed token budget?

Experiments 5 and 6 held the candidate set fixed. Experiment 7 varies the
candidate set and the final packing policy, so it is the first joint retrieval
comparison. Gold annotations are used only to measure results and to select a
configuration on the development split.

## Conditions

The sweep contains 200 pipelines: eight filters, five rankers, and five
packing policies.

Filters:

- all indexed notes, as the filtering ceiling;
- tags only and note body only;
- the tag/body union;
- the frozen tag/body filter with empty-only 5W fallback;
- the frozen filter plus siblings;
- the frozen filter plus a three-unit parent-subtree cap; and
- adaptive diffusion's positive native candidates.

Rankers:

- BM25;
- whole-note MiniLM similarity;
- the selected Experiment 5 semantic hybrid;
- the selected Experiment 6 hybrid with a 5% no-sibling graph score; and
- the Experiment 5 hybrid with 5% adaptive diffusion.

Packing policies:

- flat score order;
- round robin across sessions;
- a soft 0.10 penalty for each earlier note from the same session; and
- hard one-note and two-note limits per session.

All policies are evaluated at 512, 1,024, 2,048, and 4,096 proxy tokens. The
development objective prioritizes any exact gold note within 2,048 tokens,
then gold recall, every-gold coverage, 4,096-token coverage, MRR, and latency.

## How to run

From the repository root:

```bash
.venv/bin/python -m \
  src.evaluations.tag_graph.retrieval.experiments.filter_rank_interaction \
  --benchmark atant --benchmark locomo --benchmark longmemeval \
  --corpus-version main \
  --output-dir \
  artifacts/evaluation_results/relation_hierarchy_v1/experiments/filter_rank_interaction
```

The command writes `summary.csv`, `filter_summary.csv`, `per_query.csv`,
`development_selection.csv`, `paired_changes.csv`, `pareto.csv`,
`selected.json`, `run.json`, and a generated `summary.md`. The large complete
pipeline-by-query table is streamed through a temporary compressed file and
deleted after the selected and reference query rows are extracted.

## Selected pipeline

Development selection chooses:

```text
all indexed notes
  -> Experiment 6 semantic hybrid plus 5% localized graph
  -> flat score-order packing
```

Adaptive native filtering ties the all-notes filter because adaptive diffusion
assigns a positive score to every note in these corpora. The all-notes version
wins the final latency tie-break because it avoids running diffusion merely to
return the same candidate set.

## Held-out results

### Any exact supporting note in context

| Benchmark | Frozen Experiment 5 | Frozen Experiment 6 | Selected Experiment 7 | Selected at 4,096 tokens |
| --- | ---: | ---: | ---: | ---: |
| ATANT | 97.93% | 97.93% | **100.00%** | **100.00%** |
| LoCoMo | 88.91% | **89.47%** | **89.47%** | **93.39%** |
| LongMemEval oracle | 100.00% | 100.00% | 100.00% | 100.00% |
| Macro average | 95.62% | 95.80% | **96.49%** | **97.80%** |

Across the 2,542 evaluable held-out queries, 2,048-token coverage rises from
95.04% for Experiment 5 and 95.24% for Experiment 6 to **96.30%** for the
selected Experiment 7 pipeline. At 4,096 tokens it reaches **97.68%**.

The improvement over Experiment 6 is entirely from ATANT: using all notes
recovers 27 queries at 2,048 tokens without losing any. LoCoMo's selected
ranking is unchanged because its frozen filter already retained almost every
note that affected the final ordering.

### Complete evidence

Any-gold coverage is the primary retrieval-success measure, but many questions
have several annotated notes. Across held-out queries, the selected pipeline
places every annotated gold note inside 2,048 tokens for **80.37%** of queries
and retrieves **85.72%** of annotated gold notes on average. LongMemEval
oracle has many gold notes per query, so its any-gold coverage is 100% while
its mean exact-note recall at 2,048 tokens is only 34.41%.

This distinction is why the result should not be presented as answer accuracy.
An answer model may need only one of several annotated notes, or it may need
multiple notes for a compositional question.

## What filtering contributed

| Benchmark | Filter | Any gold ceiling | Mean notes retained |
| --- | --- | ---: | ---: |
| ATANT | Frozen filter | 97.93% | 2.44 |
| ATANT | Frozen plus siblings | 98.32% | 2.76 |
| ATANT | All notes | **100.00%** | 6.21 |
| LoCoMo | Frozen filter | 100.00% | 517.25 |
| LoCoMo | Frozen plus siblings | 100.00% | 519.16 |
| LoCoMo | All notes | 100.00% | 519.20 |
| LongMemEval oracle | Frozen filter | 100.00% | 10.62 |
| LongMemEval oracle | All notes | 100.00% | 10.70 |

The existing lexical filter is not useful for reducing LoCoMo: it retains
99.6% of its notes. On ATANT, where histories contain only about six notes,
the filter saves little work and lowers the coverage ceiling. This makes the
all-notes result appropriate for these corpora, but it does not establish that
unfiltered retrieval will scale to much larger memory collections. A useful
large-corpus filter still needs to reduce candidates substantially while
preserving the all-notes ceiling.

## Ranking comparison

On the all-notes LoCoMo candidates:

| Ranker | MRR@20 | Hit@5 | Hit at 2,048 tokens | Hit at 4,096 tokens |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 0.3670 | 49.50% | 68.53% | 75.25% |
| Whole-note semantic only | 0.3641 | 51.62% | 74.92% | 83.99% |
| Experiment 5 hybrid | **0.5481** | 74.58% | 88.91% | 93.17% |
| **Experiment 6 graph hybrid** | 0.5476 | 74.80% | 89.47% | **93.39%** |
| Adaptive 5% hybrid | 0.5493 | **74.92%** | **89.59%** | 93.28% |

The localized Experiment 6 graph hybrid was selected on development data.
Adaptive 5% is descriptively higher on held-out LoCoMo at 2,048 tokens, but it
was not selected and is substantially slower.

## Packing comparison

For the selected all-notes Experiment 6 ranker on LoCoMo:

| Packing policy | Hit at 2,048 tokens | Gold recall | Repeated-session fraction |
| --- | ---: | ---: | ---: |
| **Flat score order** | **89.47%** | **84.54%** | 71.31% |
| Soft session penalty | 80.52% | 74.82% | 23.21% |
| Session round robin | 60.36% | 53.46% | 3.55% |
| Two notes per session | 72.00% | 66.13% | 40.23% |
| One note per session | 58.23% | 51.36% | 0.00% |

Repeated sessions are often useful evidence rather than wasted context. The
hard caps and diversity policies remove supporting notes from the best session
and sharply reduce coverage. Flat packing should remain the default until a
content-level redundancy method can distinguish repeated evidence from
complementary notes in the same session.

## Conclusion

Experiment 7 raises macro any-gold coverage at 2,048 tokens to **96.49%** and
query-weighted coverage to **96.30%**, meeting the retrieval-coverage target
for these three completed corpora. LoCoMo remains the limiting benchmark at
89.47% within 2,048 tokens and 93.39% within 4,096 tokens.

The graph ranker remains part of the development-selected pipeline. Filtering
does not currently help LoCoMo, and session diversity is harmful. The next
useful work is failure analysis of the remaining LoCoMo misses, followed by a
scalable candidate filter and chronological graph adaptation.
