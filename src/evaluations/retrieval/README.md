# Retrieval method comparisons

This package evaluates reusable retrieval methods through one metric path.
Raw views are built directly from benchmark history without generated notes or
tags. Native views retain the memories produced by TagGraph or another memory
system.

Two document views are available:

- `raw_turn`: one document per canonical original interaction;
- `raw_session`: all interactions with the same recorded session ID.

BM25 and TF-IDF share the same deterministic tokenizer and return their actual
scores. The evaluator delegates relevance to each benchmark adapter and keeps
all source and interaction identifiers on grouped session documents.

Example:

```bash
.venv/bin/python -m src.evaluations.retrieval.compare_methods \
  --benchmark locomo \
  --dataset benchmark/locomo/data/locomo10.json \
  --method bm25 --method tfidf \
  --document-view raw_turn --document-view raw_session \
  --output-dir artifacts/evaluation_results/retrieval_comparison/locomo
```

Native TagGraph methods use the same evaluator while reading their own memory
corpus:

```bash
.venv/bin/python -m src.evaluations.retrieval.compare_methods \
  --benchmark longmemeval \
  --dataset benchmark/longmemeval/longmemeval_oracle.json \
  --method tag_graph --method adaptive_graph \
  --document-view native \
  --corpus-root data/four_pass_ingestion/longmemeval/longmemeval_oracle/tag_graph/openai/qwen3-small \
  --note-identity-version role_aware_messages_v2 \
  --output-dir artifacts/evaluation_results/retrieval_comparison/longmemeval/qwen3-small
```

When `--corpus-root` is provided to a mixed raw/native run, raw methods are
restricted to the same available cases. For S-Cleaned, only directories with
one role-aware note per canonical interaction are eligible.
The case limit is applied after that eligibility check, so smoke runs do not
silently lose an incomplete leading case. Native TagGraph recency is evaluated
as of the final recorded date in each case rather than the machine's current
date.

Each condition writes `per_query.csv`, `summary.csv`, `summary.json`, and
`run.json`. The top-level summary files contain all selected method/view
combinations.
By default the runner ranks the complete case index, which makes MRR exact.
`--depth` may be used for large diagnostic runs but must cover every requested
cutoff.

TagGraph-specific filtering, hierarchy, and ranking experiments remain under
`src/evaluations/tag_graph/retrieval/experiments/`. Native system comparisons
for TagGraph and A-MEM will use the same retrieval-document contract while
allowing each system to construct its own memories.

ATANT records one session per story. Its `raw_session` condition therefore has
one document per case and is a source-coverage ceiling check rather than a
meaningful ranking comparison.

## Reporting policy

Numbers generated here are controlled reproductions: methods share the same
dataset version, selected cases, relevance rules, and cutoffs. Values quoted
from another paper belong in a separate "originally reported" table with that
paper's dataset and protocol. They should not be mixed into the controlled
summary as if they came from this evaluator.

`amem` is reserved in the method registry but is not selectable yet. The
vendored A-MEM package describes itself as a convenience memory library and
directs paper reproduction to a different repository. A native A-MEM adapter
should be enabled only after it uses the official reproduction path and tracks
the original source IDs represented by every generated or updated memory.
