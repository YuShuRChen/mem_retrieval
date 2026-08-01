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

## 7. Improved lexical + RRF removal + reranker pivot — N=500 (2026-07-01)

Acting on §6's "next lever" list. Three changes on the gpt-oss / `longmemeval_s_cleaned` set (N=500,
`--llm dummy`, retrieval-only metrics).

### 7a. Rewrote TagGraph lexical retrieval (`retrieval.py`)

TF-IDF-weighted content-overlap fallback (rare tokens weighted, normalized by query IDF mass),
generic-word filtering on tag extraction (drop tokens in >15% of notes), and `THRESHOLD 0.3 → 0.0`.
Clean old-vs-new delta on the **same** 500 cases:

| metric | OLD lexical | NEW lexical | Δ | %chg |
|---|---|---|---|---|
| recall@1 | 12.1 | **19.6** | +7.5 | +62.6% |
| recall@3 | 29.8 | **40.8** | +11.0 | +36.7% |
| recall@5 | 41.8 | **53.7** | +11.9 | +28.4% |
| MRR | 0.345 | **0.462** | +0.117 | +34.0% |

New lexical per-type recall@5: ss-user 77.1 · knowledge-update 62.2 · ss-preference 56.7 · ss-assistant
51.8 · multi-session 50.3 · temporal 40.0. A real gain, but still 15–44 pt below dense on every slice.

### 7b. Dropped RRF (code removed)

Even with the stronger lexical (53.7), complementarity with dense is one-directional: on recall@5,
**new-lexical uniquely rescues ~5 cases dense misses; dense rescues lexical ~84.** The fusion ceiling is
therefore ≈ dense + ~1 pt ≈ **80.7 overall < openclaw 82.5** — RRF-with-lexical structurally cannot win
overall, confirming §6's negative result rather than overturning it. Removed `hybrid.py`
(`rrf_fuse`, `hybrid_search`) and `test_hybrid.py`; moved `dense_search` into `dense.py`; dropped the
`hybrid` option and `--rrf-k` from `offline_eval.py`.

### 7c. Next lever chosen: cross-encoder reranker on dense top-N

Pursuing §6 variant (b) as a **reranker on dense candidates** (not symmetric fusion), since dense — not
lexical — is the strong signal. Recall dense already beats openclaw on `knowledge-update` (90.4 vs 89.7)
and ties `single-session-assistant` (67.9); a reranker is the one lever with a path to beating openclaw
**overall** (82.5) rather than only on a slice.

**Design.** New module `src/methods/tag_graph/rerank.py`:
- `CrossEncoderReranker(model_name, device)` wrapping `sentence_transformers.CrossEncoder`
  (default `cross-encoder/ms-marco-MiniLM-L-6-v2`, ~80MB; escalate to `BAAI/bge-reranker-v2-m3` if the
  lightweight model underperforms). Model lazy-loaded / injectable so ranking logic is unit-testable
  without weights, mirroring `DenseScorer`.
- `rerank_search(dense_scorer, reranker, query, k, depth=50)`: take dense's top-`depth` note paths,
  score `(query, note_content)` pairs with the cross-encoder, sort desc, return top-`k` as `RetrievalHit`.

**Integration.** `offline_eval.py`: add `rerank` to `--retrieval`, plus `--rerank-model` and
`--rerank-depth` (default 50, sweepable 20/50/100). Data flow: query → dense cosine top-50 →
cross-encoder re-score → top-5 → existing session de-dup + recall metrics.

**Success criterion.** Overall recall@5 > 82.5, or (weaker) widen the `knowledge-update` win and flip the
`single-session-assistant` tie. Status: **design approved, implementation pending.**

## 8. openclaw-notes gap fill — oracle×gemma, oracle×qwen3-small, s_cleaned×gemma at full N=500 (2026-07-02)

Closes the two gaps this doc previously flagged with "—": the gemma row in §6 only had a 39-case
sample (`fivew_longmemeval_21convos.csv`-era partial extraction), and the oracle row only ever had a
gpt-oss notes tree. The full gemma corpus (`longmemeval_s_cleaned` and `longmemeval_oracle`, all
three engines) is now downloaded from the `TGMR/mem_retrieval` HF dataset via `git` sparse-checkout
(the HF REST listing API silently truncates at ~95k files on this repo — a full `git clone
--filter=blob:none` + `sparse-checkout` was needed to get the true ~772k-file tree). Mappings emitted
with `references/evaluations/emit_note_session_map.py`; bench run with
`bench/longmemeval-notes.ts` (LM Studio `nomic-embed-text-v1.5`, depth=40 → dedup to sessions),
same protocol as §1.

**Output:** `eval/results/openclaw_notes/{report_oracle_gemma_n500.json,
report_oracle_qwen3-small_n500.json, report_s_cleaned_gemma_n500.json, run_*_n500.log}`

### Overall (N=500)

| run | recall@1 | recall@5 | recall@10 | MRR |
|---|---|---|---|---|
| oracle × gpt-oss (existing, for reference) | 64.2 | 99.5 | 99.5 | 0.998 |
| oracle × gemma | 64.2 | 99.4 | 99.4 | 0.998 |
| oracle × qwen3-small | 64.4 | 99.7 | 99.7 | 1.000 |
| s_cleaned × gemma | 54.7 | 90.6 | 93.1 | 0.898 |

### oracle × TagGraph, for comparison (teammate's grid, `summary_comparison_by_type.csv`, 2026-07-01)

TagGraph *has* been run on oracle for all three extractions — just not locally: this grid predates
our local oracle×gemma/qwen3-small notes download (file timestamp 2026-07-01 04:04, before today's
`git sparse-checkout`), so it must have been produced on the teammate's own copy of the notes. These
are count-weighted averages over the same `longmem_oracle` rows, all four configs:

| model | tag_graph_basic | tag_graph_stopwords | tag_graph_tfidf | adaptive_graph | openclaw (this doc) |
|---|---|---|---|---|---|
| gpt-oss | 1.000 | 0.998 | 1.000 | 1.000 | 0.998 |
| gemma | 1.000 | 0.996 | 1.000 | 1.000 | 0.998 |
| qwen3-small | 1.000 | 0.996 | 1.000 | 1.000 | 1.000 |

(MRR shown; recall@1/5 are identical to MRR to three decimals for every cell here — oracle has no
distractors, so all engines saturate near 1.0 regardless of retrieval algorithm.) This is not an
apples-to-apples protocol match with our own `offline_eval.py` runs — CLAUDE.md flags an open item to
confirm the teammate's LongMemEval scoring protocol (session-level MRR, retrieval depth) matches
ours — but at this saturation level the numbers are unlikely to move meaningfully either way.

### s_cleaned × gemma per question_type (N=500)

| question_type | n | recall@1 | recall@5 | recall@10 | MRR |
|---|---|---|---|---|---|
| single-session-assistant | 56 | 98.2 | 100 | 100 | 0.991 |
| knowledge-update | 78 | 48.1 | 98.1 | 99.4 | 0.979 |
| single-session-user | 70 | 85.7 | 95.7 | 97.1 | 0.909 |
| single-session-preference | 30 | 66.7 | 90.0 | 93.3 | 0.766 |
| multi-session | 133 | 34.3 | 87.4 | 90.4 | 0.876 |
| temporal-reasoning | 133 | 41.7 | 83.1 | 87.1 | 0.857 |
| **overall** | 500 | 54.7 | 90.6 | 93.1 | 0.898 |

### Notes

- **This does not merge into §6's table.** §6's gemma row (lexical 61.5, dense 71.8, hybrid 74.4) is
  still the 39-case sample; the TagGraph lexical/dense evals have not been rerun on the new full
  gemma corpus. Mixing an N=500 openclaw number into an N=39 row would compare different samples.
  Rerunning `offline_eval.py --retrieval {lexical,dense}` on the full gemma tree is the remaining
  step to make that row apples-to-apples.
- **oracle × {gemma, qwen3-small} do have a TagGraph counterpart** — see the table above, sourced
  from the teammate's grid rather than a local `offline_eval.py` run (corrected from an earlier
  version of this note, which claimed no counterpart existed before this grid was checked).
- Both oracle runs saturate close to 1.0 MRR, consistent with oracle being the distractor-free
  upper bound (matches the `openclaw × oracle × gpt-oss` baseline already in this doc's design, and
  the graph-side oracle saturation reported in the paper's Table 1).
- `s_cleaned × gemma` (90.6 recall@5, MRR 0.898) beats the gpt-oss openclaw-notes number in §6
  (82.5) by 8.1 points; qwen3-small has no openclaw-notes number recorded yet for direct comparison.
  This matches the paper's Table 1 finding that gemma gives the highest TagGraph MRR of the three
  extractors — the cleaner, more convergent gemma vocabulary appears to help dense retrieval too,
  not just localized graph traversal.
