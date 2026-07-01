# LongMemEval — openclaw vs TagGraph on the *same* extracted notes (controlled retrieval)

**Dataset:** `longmemeval_s_cleaned` · `gpt-oss` extraction (500 cases)
**Corpus (identical for both engines):** `data/longmemeval/longmemeval_s_cleaned/tag_graph/openai/gpt-oss/<qid>/*.md` (5W notes, `ontology.md` excluded)
**openclaw pipeline:** `~/openclaw-memory-bench/openclaw-src/bench/longmemeval-notes.ts` (LM Studio `nomic-embed-text-v1.5`, depth=40 → dedup to sessions)
**TagGraph baseline:** `references/evaluations/offline_eval.py` → `references/evaluations/results/offline_eval_depth40_gpt-oss.csv`
**Metric:** session-level `recall@k = |top-k ∩ gold|/|gold|`, MRR (identical definition both engines; retrieval-only, no QA)
**Output:** `eval/results/openclaw_notes/{report_s_cleaned_gpt-oss_n500.json, compare_s_cleaned_gpt-oss.md, run_*.log}`
**Design:** `docs/superpowers/specs/2026-06-30-openclaw-vs-taggraph...design.md` (Experiment B)
**Date:** 2026-06-30

This is the **controlled** comparison: both engines index the **exact same** pre-extracted 5W notes, so the only variable is the **retrieval algorithm** — dense-vector (openclaw) vs graph/tag walk (TagGraph). It removes the confound in the earlier native run (where openclaw indexed *raw sessions* and TagGraph indexed *lossy 5W notes*).

---

## 1. Results (N=500, k up to 40 before de-dup)

| question_type | engine | recall@1 | recall@5 | MRR |
|---|---|---|---|---|
| **overall** | **openclaw** | **49.3** | **82.5** | **0.820** |
| **overall** | **TagGraph** | **12.1** | **41.8** | **0.345** |
| single-session-user | openclaw | 82.9 | 97.1 | 0.900 |
| single-session-user | TagGraph | 25.7 | 64.3 | 0.415 |
| single-session-preference | openclaw | 73.3 | 93.3 | 0.804 |
| single-session-preference | TagGraph | 16.7 | 43.3 | 0.278 |
| multi-session | openclaw | 35.9 | 94.3 | 0.920 |
| multi-session | TagGraph | 6.6 | 39.3 | 0.368 |
| knowledge-update | openclaw | 46.2 | 89.7 | 0.940 |
| knowledge-update | TagGraph | 12.8 | 51.3 | 0.440 |
| temporal-reasoning | openclaw | 33.6 | 62.6 | 0.669 |
| temporal-reasoning | TagGraph | 8.6 | 30.0 | 0.297 |
| single-session-assistant | openclaw | 67.9 | 67.9 | 0.679 |
| single-session-assistant | TagGraph | 12.5 | 33.9 | 0.217 |

`ingest_mean ≈ 16 s/case` (openclaw embeds ~244–311 notes/case via LM Studio); search p50 ≈ 21 ms. TagGraph does no embedding.

---

## 2. Finding: **H2 (algorithm-bound), decisively**

On **identical** extracted notes, openclaw's dense retrieval beats TagGraph's graph walk on **every question type**, roughly **2× recall@5 overall (82.5 vs 41.8)** and **~4× recall@1 (49.3 vs 12.1)**.

This settles the hypothesis from the design doc:
- **H1 (extraction-bound) is rejected.** TagGraph's low native score is *not* mainly because the 5W extraction throws away information — openclaw reads the same lossy notes and still retrieves ~2× better.
- **H2 (algorithm-bound) is supported.** The deficit is the **tag/graph retrieval itself**, which under-ranks the correct session relative to dense cosine even with the same evidence on disk.

TagGraph's *best* type (single-session-user, 64.3) still sits below openclaw's *worst* (temporal-reasoning, 62.6).

---

## 3. Per-type nuance (what to dig into next)

- **openclaw weakest on `temporal-reasoning`** (r@5 62.6, 40 misses) and **`single-session-assistant`** (r@5 67.9). Dense embeddings struggle when the query hinges on *when* rather than *what*, and on assistant-authored content that the user-centric 5W notes capture thinly.
- **`single-session-assistant` is flat across k for openclaw** (67.9 at k=1/5/10): when the gold session isn't rank-1 it is absent from the whole top-40 — i.e. a hard *representation* miss, not a ranking-depth miss. Worth inspecting the notes for those 18 misses.
- **`multi-session` favors openclaw hugely at k=5** (94.3 vs 39.3) but its r@1 is only 35.9 — multiple gold sessions, dense finds most within 5, TagGraph barely finds one.

---

## 4. Caveats / scope

- **Retrieval-only.** No QA/answer accuracy here (`answer_f1/em` not computed). LLM-judge QA is a separate milestone.
- **Single embedding model** (`nomic-embed-text-v1.5`) and **single extraction variant** (`gpt-oss`). The extraction-quality ablation (qwen3-small / gemma) and an embedder robustness check are future runs.
- **openclaw pays an embedding cost** (~16 s/case ingest); TagGraph is embedding-free. The efficiency gap is real and part of the eventual story.
- BM25 and plain-dense baselines are not yet in — they'd place both engines on a known spectrum.
- **The comparison is fair, verified.** A final whole-feature review reproduced every number from source and confirmed metric parity (same depth-40→dedup→slice-to-k, same recall definition, shared `map_notes_to_sessions`); the 30 empty-map cases score 0 symmetrically on both engines. The one residual asymmetry (openclaw excludes `ontology.md` from its index; TagGraph may spend a depth-40 slot on it) can only *mildly disadvantage TagGraph* — the gap is not an artifact.
- **Root cause of the gap: TagGraph retrieval is pure-lexical** (`tag_graph/retrieval.py`: tag-token match + keyword substring overlap, **no embeddings**) vs openclaw's dense cosine. On a paraphrase-heavy benchmark, dense > lexical is the *expected* IR result — this rejects H1 (extraction loss) and localizes the deficit to the lexical retrieval, which motivates a **hybrid (graph structure + dense)** follow-up rather than abandoning structure.

---

## 5. Next
- ~~Extraction ablation (qwen3-small / gemma)~~ — done, see §6.
- ~~plain-dense baseline~~ — done (`--retrieval dense`), see §6.
- Diagnose the 40 `temporal-reasoning` and 18 `single-session-assistant` openclaw misses.
- Neo4j GraphRAG as a third engine (design title; pending stack decision).
- BM25 baseline still open.

---

## 6. Hybrid (RRF) + plain-dense + extraction ablation — N=500 (2026-07-01)

Ran `offline_eval.py --retrieval {dense,hybrid}` (nomic via LM Studio, depth=40) over the same
notes, across three extraction models. `dense` = 1 note → 1 vector, cosine (the bare-semantic
baseline, note-level). `hybrid` = RRF(K=60) of TagGraph's lexical ranking + the dense ranking.

### Overall recall@5

| extraction | lexical (TagGraph) | **dense** | **hybrid (RRF)** | openclaw (chunk-dense) |
|---|---|---|---|---|
| gpt-oss (500) | 41.8 | **79.7** | 74.4 | 82.5 |
| qwen3-small (500) | 38.9 | **84.6** | 78.7 | — |
| gemma (39) | 61.5 | 71.8 | **74.4** | — |
| oracle·gpt-oss (500) | 92.9 | **99.9** | 99.9 | — |

### gpt-oss per question_type (recall@5)

| question_type | openclaw | dense | hybrid | lexical |
|---|---|---|---|---|
| single-session-user | 97.1 | 95.7 | 94.3 | 64.3 |
| single-session-preference | 93.3 | 90.0 | 70.0 | 43.3 |
| multi-session | 94.3 | 88.9 | 81.9 | 39.3 |
| knowledge-update | 89.7 | 90.4 | 85.9 | 51.3 |
| temporal-reasoning | 62.6 | 58.6 | 56.4 | 30.0 |
| single-session-assistant | 67.9 | 67.9 | 60.7 | 33.9 |
| **overall** | **82.5** | **79.7** | **74.4** | **41.8** |

### Findings

1. **Plain note-dense ≈ openclaw.** Our naive "1 note = 1 vector" dense reaches 79.7 vs openclaw's
   chunk-level 82.5 — ~97% of it, and it *beats* openclaw on `knowledge-update` (90.4 vs 89.7).
   So openclaw's extra engineering (chunking, query expansion, sqlite-vec) buys only ~3 pt here;
   **the embedding, not the engine, does the work.** (This is the §7.1 plain-dense baseline result.)
2. **Naive RRF hybrid HURTS on the big sets.** hybrid < dense on gpt-oss (74.4 vs 79.7) and
   qwen3-small (78.7 vs 84.6), and on **every** question_type. Fusing a strong ranker (dense) with a
   weak one (lexical, 41.8) at equal RRF weight regresses toward the weak one: a wrong note the
   lexical ranker likes gets an RRF boost that displaces a correct dense hit. **§7.3 success
   criterion FAILED** — hybrid beat openclaw neither overall nor on the weak types (temporal 56.4 <
   62.6; assistant 60.7 < 67.9).
3. **The one exception is gemma** (weakest extraction, N=39): hybrid 74.4 > dense 71.8 — when the
   dense signal is itself weaker, the lexical signal adds rather than subtracts. Suggestive but small-N.
4. **Extraction quality matters for dense, not the ranking order:** qwen3-small notes give the best
   dense recall (84.6 > gpt-oss 79.7 > gemma 71.8), but dense > hybrid > lexical holds throughout.

### Interpretation & next lever

The hoped-for "structure rescues TagGraph via hybrid" did **not** happen with equal-weight RRF —
because the lexical ranker is too weak to be an equal partner. This is an honest negative result for
naive RRF, with a clear diagnosis and the design's pre-registered fallbacks (§7.3):
- **Weighted / dense-primary fusion** (down-weight or gate the lexical list) — likely recovers dense's
  79.7 and *maybe* edges past it where lexical genuinely helps.
- **Lexical-as-reranker on dense candidates** (variant b) rather than symmetric fusion.
- **Graph-expansion** (variant c) targeted only at `temporal-reasoning` / `single-session-assistant`,
  the two types where dense itself is weakest.

The bigger strategic read: on pure retrieval recall, **the contribution is unlikely to be "structure
beats/complements dense at recall."** The more defensible stories now are (a) **efficiency** — note-dense
matches openclaw without its engineering; (b) **QA answer-accuracy / token-cost** (§7.4), where structure
may pay off even at lower recall; (c) the **temporal/assistant** niche where all dense variants are weak.
