# Reviewer-requested experiments (COLM 2026 camera-ready)

Copies of the three experiments added in response to the COLM review (accepted 2026-07-29,
7/5/7). **These are reference copies** — the working originals stay at the paths below and
are what's wired into imports (`longmemeval_loader.py`, `retrieval.py`, etc. resolve
relative to `references/evaluations/`), so run the scripts from their original locations,
not from here.

| Folder | Reviewer | Question | Original location |
|---|---|---|---|
| `adaptive_graph_ablation_nMMu/` | nMMu (+ AC) | Is AdaptiveGraph's win from PPR diffusion, or from the chronological edges / TF-IDF seeding it also adds? | `references/evaluations/adaptive_graph_ablation.py`, `references/evaluations/atant_adaptive_ablation.py` |
| `distractor_density_sweep_SpWG/` | SpWG | Redo the topic-dilution evidence inside one controlled dataset instead of a LongMemEval-vs-ATANT crossover | `references/evaluations/subsample_dilution.py` |
| `bm25_tfidf_baseline/` | (unattributed) | Add BM25 plus a genuine (not overlap-ratio) TF-IDF baseline | `references/evaluations/lexical_baseline_eval.py`, `src/methods/tag_graph/bm25.py`, `src/methods/tag_graph/tfidf.py` |

Each subfolder has its own `README.md` (copied from `wiki/`) with results and design notes.
