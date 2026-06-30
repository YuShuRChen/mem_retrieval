# Design — openclaw vs TagGraph: Controlled Retrieval-Engine Comparison

**Status:** Draft for review
**Date:** 2026-06-30
**Author:** ambery (with Claude Code)
**Target venue:** COLM 2026 workshop
**Related:**
- `wiki/longmemeval-retrieval-only-graph-memory-vs-baselines.md`
- `wiki/taggraph-extraction-model-comparison.md`
- `references/evaluations/offline_eval.py` (TagGraph offline eval)
- `~/openclaw-memory-bench/openclaw-src/bench/longmemeval.ts` (runnable native openclaw bench)

---

## 1. Motivation & research question

We compare two long-term agent-memory retrieval philosophies on LongMemEval:

- **TagGraph** (`src/methods/tag_graph/`) — extracts each session into structured **5W
  notes + ontology**, retrieves by a **tag/graph walk** (no embeddings).
- **openclaw** (`~/openclaw/`, ported under `src/methods/openclaw/`) — chunks markdown,
  **embeds** each chunk into `sqlite-vec`, retrieves by **dense cosine** search.

A prior full run of openclaw's **native** bench (raw session = 1 `.md`, `nomic-embed-text-v1.5`)
scored **recall@5 = 0.936 / recall@1 = 0.842** on LongMemEval-S (N=500), versus TagGraph's
offline eval at **recall@5 ≈ 0.33–0.36**. But that comparison is **confounded**: openclaw
indexed *raw full sessions* while TagGraph indexed *lossy 5W extractions*. The gap may be
caused by the corpus (raw vs extracted), not the retrieval algorithm.

**Research question (this spec):** *When both engines index the **same** extracted-note
corpus, does dense-vector retrieval still beat graph/tag retrieval — and on which question
types?* This isolates the **retrieval algorithm** from the **extraction step**, which is the
scientifically meaningful and publishable comparison.

### Hypotheses
- **H1 (extraction-bound):** Feeding openclaw the same 5W notes drops its recall toward
  TagGraph's range → TagGraph's deficit is mostly **lost information in extraction**, not the
  graph walk.
- **H2 (algorithm-bound):** openclaw stays well above TagGraph on the same notes → the
  **graph/tag retrieval itself** underperforms dense retrieval.
- Either outcome is a clean, reportable finding. The per-question-type split is expected to
  be nuanced (dense strong on single-session factoid; structure potentially competitive on
  multi-session / temporal).

---

## 2. Scope (decided)

- **Experiment B — controlled, same-corpus.** Both engines index the **same TagGraph
  pre-extracted `.md` notes**. (Native-vs-native, Experiment A, is explicitly out of scope
  here; its headline numbers already exist and can be cited as context.)
- **Granularity:** retrieval scored at **session level** (LongMemEval `answer_session_ids`),
  matching `offline_eval.py`.
- **Primary metric:** recall@1 / recall@5 / recall@10, MRR. **QA / LLM-judge answer accuracy
  is a separate later milestone** (see §7), not part of this controlled retrieval study.
- **Embedding model:** **`nomic-embed-text-v1.5` via LM Studio** — same as the existing
  native run, so numbers share a baseline. Embedding strength is *not* the studied variable
  (nomic already reaches 0.936 natively); BGE-M3 is an optional robustness check only.
- **Datasets / corpora (in priority order):**
  1. `longmemeval_s_cleaned` · `gpt-oss` extraction (500 cases) — primary.
  2. `longmemeval_s_cleaned` · `qwen3-small`, `gemma` — **extraction-quality ablation**
     (the headline ablation we uniquely have; gemma only has 39 cases extracted).
  3. `longmemeval_oracle` · `gpt-oss` — sanity/ceiling.
  4. ATANT subsets — stretch; needs its own loader (deferred).

---

## 3. Key finding that reshapes the engineering

A **runnable** openclaw bench already exists at
`~/openclaw-memory-bench/openclaw-src/` (deps installed: `node_modules`, `sqlite-vec`).
`bench/longmemeval.ts` already does, per instance: wipe memory → write sessions as `.md` →
`manager.sync({force:true})` (ingest+embed) → `manager.search(question, {maxResults})` →
rank `answer_session_ids` → aggregate recall/MRR/latency overall + per question_type.

So we **do not build openclaw from scratch and do not finish the Python stub**
(`src/methods/openclaw/graph.py`). We **adapt the existing bench** to ingest TagGraph notes
instead of raw sessions. This is the smallest change that yields the controlled comparison.

---

## 4. Architecture

Three units, each independently testable:

```
                 mem_retrieval (repo)                         openclaw-memory-bench (external, has deps)
┌──────────────────────────────────────────┐        ┌─────────────────────────────────────────────┐
│ (U1) note→session mapping emitter (Python) │        │ (U2) longmemeval-notes.ts  (TS bench variant) │
│   reuse offline_eval.map_notes_to_sessions │  JSON  │   - per case: copy note dir → memoryDir       │
│   → data/.../<model>/_mapping.json         │ ─────▶ │   - sync (embed via LM Studio nomic)          │
│                                            │        │   - search(question, depth=40)                │
│ (U3) result ingester (Python)              │ ◀───── │   - map note hits → sessions (U1 JSON) → dedup│
│   openclaw report.json + TagGraph CSV      │ report │   - recall@1/5/10 + MRR at session level       │
│   → unified comparison table               │ .json  │   - aggregate overall + per question_type      │
└──────────────────────────────────────────┘        └─────────────────────────────────────────────┘
```

### U1 — note→session mapping emitter (Python, in repo)
- New small script, e.g. `references/evaluations/emit_note_session_map.py`.
- For each case, reuse `offline_eval.map_notes_to_sessions(case, case_dir)` (already proven).
- Emit `{question_id: {note_filename: session_id}}` to a single JSON per (dataset, model).
- **Why a sidecar JSON, not TS logic:** the mapping depends on session datetime ordering and
  is already correct in Python; re-porting to TS risks drift. TS only consumes it.

### U2 — `longmemeval-notes.ts` (TS, in the bench repo)
A copy of `bench/longmemeval.ts` with two changes to the per-instance loop:
- **Write step (5b):** instead of `sessionToMarkdown` per session, **copy the case's note
  directory** `<NOTES_ROOT>/<question_id>/*.md` (excluding `ontology.md`) into `memoryDir`.
- **Rank step (5e):** `path.basename(hit.path,'.md')` is now a **note filename**; convert via
  the U1 mapping to a `session_id`, **dedup** preserving order, then find best rank among
  `answer_session_ids`. Score recall@1/5/10 over the **deduped session list**.
- **Decoupled depth:** call `search` with `maxResults = RETRIEVAL_DEPTH (=40)` then dedup to
  sessions and score @k — mirrors `offline_eval.py`'s depth/k decoupling so neither engine is
  unfairly throttled by de-dup.
- New env: `BENCH_NOTES_ROOT`, `BENCH_MAPPING`. Reuse existing knobs (`BENCH_DATASET`,
  `BENCH_LIMIT/OFFSET/TOPK`, `BENCH_LM_BASE/MODEL`, `BENCH_HOME`, `BENCH_REPORT`).

### U3 — result ingester (Python, in repo)
- Parse openclaw `report.json` + the TagGraph `offline_eval_*.csv` for the same
  (dataset, model).
- Emit one comparison table (per question_type) → `eval/results/` + a wiki write-up.

---

## 5. Data flow (one (dataset, model) run)

1. `offline_eval.py` (TagGraph) already produces `offline_eval_<model>.csv` — **rerun if
   stale** to lock config (depth=40, k matched).
2. **U1**: emit `_mapping.json` for `data/longmemeval/<dataset>/tag_graph/openai/<model>`.
3. **U2**: run TS bench with `BENCH_NOTES_ROOT=<that dir>`, `BENCH_DATASET=<dataset>.json`,
   `BENCH_MAPPING=<_mapping.json>`, `BENCH_LM_MODEL=nomic-embed-text-v1.5` (LM Studio up) →
   `report.json`.
4. **U3**: fold both into a comparison table + per-type breakdown.

---

## 6. Fairness controls (must hold for the result to be publishable)

- **Identical corpus:** byte-for-byte the same note files for both engines (no re-extraction).
- **Identical scoring:** session-level recall@k, same `answer_session_ids`, same dedup, same
  retrieval depth (40) → k.
- **Fixed embedding model** across all cases of a run; one index dir per model (dims differ).
- **Per-case isolation:** memory dir + sqlite index wiped between cases (bench already does).
- **Determinism:** temperature 0 where any LLM is involved; seeded distractors if used.
- **Report cost too:** ingest ms / search ms / chunk count — openclaw pays embedding cost,
  TagGraph does not; the efficiency contrast is part of the story.

---

## 7. COLM framing & what still must be added (beyond this spec)

This controlled retrieval study is the **core**, but a workshop submission also needs:
- **LLM-judge QA accuracy** (LongMemEval protocol) replacing the current weak
  `token_f1 / exact_match` in `offline_eval.py`. *(separate milestone)*
- **Second benchmark:** **LoCoMo** (needs pre-extraction; not yet done) for generalization.
- **Extraction-quality ablation:** gpt-oss vs qwen3-small vs gemma notes — *we already have
  these*, this is the differentiating analysis.
- **Per-type finding** stated as a conditional claim, not a single average.

### 7.1 Baseline retrievers (in scope — two concrete units)

Both engines under study are full *systems*; we add two clean reference points so reviewers
can locate the numbers on a known spectrum:

```
  BM25 (lexical floor)  <  plain dense (bare semantic)  <  openclaw (semantic + engineering)
                                       ?
                          TagGraph (graph/tag) lands where on this line?
```

Both baselines index the **exact same note corpus** and use the **same session-level
scoring** (note hit → U1 mapping → dedup → recall@1/5/10, MRR, depth=40→k) as §4–§6, so they
slot directly into the U3 comparison table. They are **pure Python, in-repo, no openclaw
dependency**.

**U4 — BM25 baseline** (`references/evaluations/baselines/bm25_baseline.py`)
- Sparse lexical retrieval over the per-case notes (one "document" = one note, `ontology.md`
  excluded). Use `bm25s` (or `rank_bm25`) with default Okapi-BM25 params; fixed tokenizer
  (lowercase, simple split) recorded in the report.
- Per case: rank all notes for the question, take top `depth=40`, map→session, dedup, score.
- Output: `report.json` in the same schema U3 consumes. Cost: seconds (no GPU, no embedding).
- Role: the **floor**. Any method that cannot beat BM25 is not contributing retrieval value.

**U5 — plain-dense baseline** (`references/evaluations/baselines/dense_baseline.py`)
- The bare semantic control: **1 note = 1 vector** (no chunking, no query expansion, no
  sqlite-vec engineering), cosine top-k. Use the **same embedding model as openclaw
  (`nomic-embed-text-v1.5` via LM Studio)** so the only difference vs openclaw is openclaw's
  engineering layer (chunking, `query-expansion.ts`, hybrid FTS).
- Reuse/caches embeddings where possible; per case: embed notes + question, cosine rank,
  top `depth=40`, map→session, dedup, score. Same `report.json` schema.
- Role: isolates **"does openclaw's engineering beat naive embedding?"** If U5 ≈ openclaw,
  openclaw's value is not in the retrieval algorithm; if openclaw ≫ U5, its chunking/query
  handling is a real contribution.

Recommended order: this spec's controlled retrieval (TagGraph vs openclaw) → **U4 BM25 + U5
dense baselines** → LLM-judge metric → extraction ablation → LoCoMo.

---

## 8. Out of scope
- Finishing the Python `OpenClaw` adapter (`graph.py`) — superseded by reusing the TS bench.
- Native-vs-native (Experiment A) re-runs — numbers already exist; cite as context only.
- ATANT through this pipeline (needs a dedicated loader) — deferred.
- Vendoring the external bench into the repo — note as a later reproducibility task.

---

## 9. Open questions
1. **Bench location:** keep `longmemeval-notes.ts` in the external bench repo (has deps), or
   vendor a minimal runnable copy into `mem_retrieval`? (Default: external now, vendor later.)
2. **Chunking:** TagGraph notes are tiny; do we let openclaw chunk them (default) or force
   1 note = 1 chunk? (Default: openclaw default chunking; revisit if it splits 5W notes.)
3. **Robustness embedder:** run BGE-M3 as a second model, or skip for the first result?
   (Default: skip first pass; add only if a reviewer-style "is it embedder-specific?" needs it.)
