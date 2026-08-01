# mem_retrieval — Wiki

Internal notes, experiment write-ups, and model comparisons for the
graph-memory / TagGraph work.

## Pages

- [TagGraph Extraction — Model Comparison (gemma vs qwen3-small vs gpt-oss)](taggraph-extraction-model-comparison.md)
  — quality analysis of the three NRP models on ATANT `core` (50 stories). _2026-06-14_
- [LongMemEval — qwen3-small (s_cleaned) quality + qwen3-big (oracle) failure](longmemeval-qwen3-runs-and-reasoning-pitfall.md)
  — qwen3-small s_cleaned is good; qwen3-big oracle is empty (reasoning can't be disabled on NRP → 500/empty/timeout). _2026-06-15_
- [LongMemEval — Retrieval-only: graph_memory vs baselines](longmemeval-retrieval-only-graph-memory-vs-baselines.md)
  — first retrieval measurement (20-case pilot): graph_memory recall@5 0.45 vs full_history 0.05 vs no_memory 0; 11/20 missed, diagnosis pending. _2026-06-16_
- [LongMemEval — openclaw vs TagGraph on the *same* extracted notes](longmemeval-openclaw-vs-taggraph-same-notes.md)
  — controlled retrieval (N=500, gpt-oss notes): openclaw dense recall@5 82.5 vs TagGraph graph-walk 41.8 → deficit is algorithm-bound (H2), not extraction-bound. _2026-06-30_

## Conventions

- One page per topic, kebab-case filename, linked from this index.
- Experiment write-ups: state dataset, pipeline entrypoint, output path, and date up top.
