# BM25 vs. proper TF-IDF, flat lexical baselines on LongMemEval-S

**Date:** 2026-08-04
**Runner:** `references/evaluations/lexical_baseline_eval.py`
**Scorers:** `src/methods/tag_graph/bm25.py` (BM25Okapi), `src/methods/tag_graph/tfidf.py` (new — sklearn TfidfVectorizer, smoothed IDF, L2 cosine)
**Corpus:** `data/longmemeval/longmemeval_s_cleaned/tag_graph/openai/{gpt-oss,qwen3-small,gemma}/legacy_2026-06_unversioned` (the corpus behind the paper's Table 1 numbers), full N=500
**Output:** `eval/results/lexical_baseline_2026-08-04/` — 6 per-instance CSVs
**Reason:** reviewer asked for BM25 in the paper; we wanted a genuine TF-IDF ranker
(not `retrieval.py`'s `tag_graph_tfidf`, which is an IDF-weighted overlap ratio
over a token *set* with no term-frequency term at all) as the comparison point.

## Two bugs fixed before these numbers are trustworthy

1. **BM25's tokenizer was silently deduping every document.** `bm25.py` tokenized
   via `query_tokens()`, which returns a `set`. Fed to `BM25Okapi`, this makes
   every document's term frequency collapse to 1 and its `doc_len` become
   vocabulary size instead of word count — BM25's TF saturation and length
   normalization were both inert. Added `query_token_list()` (same
   normalization, keeps duplicates and order) and switched `bm25.py` to it.
   `tfidf.py` shares the same tokenizer, so the two baselines differ only in
   ranking function.
2. **`evaluate_benchmark.py` is the wrong harness for paper-comparable numbers.**
   Its note index rejects any case whose haystack lists the same session
   twice (13/500 cases do), which the retired `offline_eval.py` never checked —
   this is the same ~0.046 MRR drift the 2026-08-02 BM25 rescue commit flagged
   and the 2026-08-03 AdaptiveGraph ablation (`wiki/adaptive-graph-ablation-2026-08-03.md`)
   diagnosed and worked around. This script follows that precedent: it reuses
   `longmemeval_loader.py` + `metrics.py` + `map_notes_to_sessions` directly,
   same retrieve-depth-40 → map-to-session → dedupe-preserving-rank →
   recall@1/3/5 + full-length MRR loop as `adaptive_graph_ablation.py`. That
   makes these numbers directly comparable to that ablation's AdaptiveGraph
   rows (below), but **not** directly comparable to the teammate-grid protocol
   Table 1 currently draws from (see Protocol note at the bottom).

## Results

| model | variant | r@1 | r@3 | r@5 | MRR |
|---|---|---|---|---|---|
| gpt-oss | BM25 | 0.4805 | 0.7268 | 0.7830 | **0.7944** |
| gpt-oss | TF-IDF (proper) | 0.4476 | 0.6876 | 0.7491 | 0.7560 |
| qwen3-small | BM25 | 0.5202 | 0.7759 | 0.8302 | **0.8467** |
| qwen3-small | TF-IDF (proper) | 0.4846 | 0.7325 | 0.8040 | 0.8064 |
| gemma | BM25 | 0.5274 | 0.8059 | 0.8505 | **0.8672** |
| gemma | TF-IDF (proper) | 0.4983 | 0.7650 | 0.8308 | 0.8327 |

BM25 beats proper TF-IDF by 0.03–0.04 MRR on every model — a normal, textbook-sized
gap, unlike the ≈2x gap between the old numbers (BM25 0.759 vs `tag_graph_tfidf`
0.428, gpt-oss) that was really comparing a full BM25 implementation against
retrieval.py's overlap-ratio hack, not against a real TF-IDF ranker.

## Same-protocol cross-check against AdaptiveGraph (the paper's full method)

`adaptive_graph_ablation.py` scores under the identical loader/metrics/mapping,
so its `full` and `no_fileseed` (graph-only, no lexical seed) rows are the fair
comparison point, computed here from `artifacts/evaluation_results/ablation/adaptive_ablation_{full,no_fileseed}_<model>.csv`:

| model | AdaptiveGraph (full) MRR | AdaptiveGraph (no lexical seed) MRR | BM25 MRR | TF-IDF MRR |
|---|---|---|---|---|
| gpt-oss | 0.7776 | 0.6589 | **0.7944** | 0.7560 |
| qwen3-small | 0.8258 | 0.7430 | **0.8467** | 0.8064 |
| gemma | 0.8519 | 0.6621 | **0.8672** | 0.8327 |

**A flat BM25 baseline with no graph, no ontology, and no diffusion beats the
paper's full AdaptiveGraph method on all three extraction models**, under the
protocol matched to the paper's own ablation. Proper TF-IDF lands close behind
AdaptiveGraph-full on gpt-oss and gemma, and meaningfully behind on qwen3-small.
This extends 2026-08-03's finding directly: that ablation already showed
AdaptiveGraph's advantage over bounded graph search is "worth 0.119 MRR [on
gpt-oss] and several times anything diffusion contributes" and comes from its
lexical (TF-IDF file-seed) component, not the graph. These numbers show that
component, run standalone with no graph at all, is not just the dominant part
of AdaptiveGraph — it's stronger than the whole thing.

## Protocol note — do not merge directly into Table 1

The teammate grid backing Table 1 (`artifacts/evaluation_results/summaries/summary_comparison.csv`)
reports `adaptive_graph` MRR of 0.768 (gpt-oss) / 0.817 (qwen3-small) / 0.844 (gemma),
close to but not identical to the `full` rows above (+0.01, +0.009, +0.008) — small
and consistent with the previously-documented drift. Its `recall_at_1` values,
however, diverge much more sharply (e.g. gpt-oss adaptive_graph r@1 0.726 in the
teammate grid vs 0.462 here), which is not explained by the session-dedup issue
alone and has not been further diagnosed. Treat the r@1 column as protocol-
sensitive; MRR is the safer number to anchor cross-protocol comparisons on.
Before putting BM25/TF-IDF rows into the paper, either get the teammate to
re-run both variants on their protocol, or explicitly document in the paper
that this table uses the ablation-matched protocol rather than the teammate
grid's.
