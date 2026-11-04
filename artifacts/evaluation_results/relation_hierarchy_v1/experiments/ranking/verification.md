# Experiment 5 verification checkpoint

Created: 2026-10-13

This checkpoint lets another researcher audit the completed Experiment 5 run
without the 80 MB all-condition per-query table.

The generated `run.json` records base commit
`9575c35e91d05f6f44765a80e16e6c925dd429fe`. The completed result, compact
query-level evidence, tests, and this verification note were published in
commit `31a3787`. A final paper rerun should record the final immutable paper
tag directly.

## Corpus accounting

- ATANT: 1,835 queries.
- LoCoMo: 1,986 queries, of which 1,979 have evaluable exact-note labels.
- LongMemEval oracle: 500 complete and evaluable cases.
- LongMemEval S-cleaned: 490 complete and evaluable Qwen3-small cases out of
  500 dataset cases.

For S-cleaned, a case is complete only when the number of indexed Markdown
notes equals the number of source interactions. Ten partial case directories
are excluded before split assignment and percentage calculation:
`a40e080f`, `b759caee`, `505af2f5`, `gpt4_8279ba03`, `2133c1b5_abs`,
`a3045048`, `gpt4_5438fa52`, `603deb26`, `c2ac3c61`, and `8cf4d046`.

## Selected configuration

Development selection chose `combined_neural50_hybrid_50`: an equal mixture
of the deterministic score and the combined tag-and-note embedding score,
followed by a 50% prior from the best note in the same source session.

On all 490 completed S-cleaned cases, this configuration produced:

| Metric | Result |
| --- | ---: |
| Evaluable cases | 490/490 |
| Candidate set contains a gold note | 100.00% |
| Note MRR@20 | 0.9439 |
| Note Hit@5 | 97.35% |
| Exact-source hit within 2,048 proxy tokens | 95.71% |
| Exact-source recall within 2,048 proxy tokens | 30.85% |
| Session MRR@5 diagnostic | 0.9515 |

The paper-style held-out subset contains 332 completed S-cleaned cases. Its
corresponding MRR@20 is 0.9391, Hit@5 is 97.59%, and 2,048-token hit is 95.18%.

## Reproduction and included files

Run from the repository root:

```bash
.venv/bin/python -m src.evaluations.tag_graph.retrieval.experiments.ranking \
  --corpus-version relation_hierarchy_v1 \
  --output-dir artifacts/evaluation_results/relation_hierarchy_v1/experiments/ranking
```

- `run.json`: corpus identities, model revision, sweep, and command metadata.
- `selected.json`: selected configuration and selection rule.
- `development_selection.csv`: every configuration's development aggregate.
- `summary.csv`: all benchmark, configuration, and split aggregates.
- `queries.csv`: one candidate-ceiling row per query.
- `selected_per_query.csv`: auditable selected-ranker output per query.
- `offline_indexing.csv`: indexing time and truncation diagnostics.

The omitted `per_query.csv` contains every sweep condition and can be
regenerated with the command above.

## Checks

- Retrieval tests: 116 passed.
- The selected condition is unchanged from the preceding three-benchmark run.
- For the selected condition, ATANT, LoCoMo, and LongMemEval-oracle aggregate
  quality metrics reproduce exactly. Some non-selected LoCoMo sweep rows move
  slightly because the newly pulled corpus changed tie ordering and packing;
  those changes do not affect the selected configuration's reported metrics.
