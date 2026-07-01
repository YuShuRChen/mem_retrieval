# Design — openclaw vs TagGraph (+ Neo4j GraphRAG): Controlled Retrieval-Engine Comparison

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

We compare long-term agent-memory retrieval philosophies on LongMemEval:

- **TagGraph** (`src/methods/tag_graph/`) — extracts each session into structured **5W
  notes + ontology**, retrieves by a **tag/graph walk** (no embeddings).
- **openclaw** (`~/openclaw/`, ported under `src/methods/openclaw/`) — chunks markdown,
  **embeds** each chunk into `sqlite-vec`, retrieves by **dense cosine** search.
- **Neo4j GraphRAG** (`src/methods/neo4j_graph/`, added by this spec — see §7.2) — builds an
  **entity property graph** from the *same* 5W notes and retrieves by **Cypher variable-length
  multi-hop traversal** (no embeddings). A *second, distinct* graph algorithm: TagGraph walks a
  tag→topic→file graph by ontology distance; Neo4j walks entity→entity co-occurrence paths.

Adding Neo4j turns the headline "dense vs graph" question into **dense vs two distinct graph
algorithms**, isolating *which* graph retrieval as well as *graph vs dense*. The core scope and
fairness controls below (§2, §6) hold identically for all three engines.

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

### Result — Experiment B, `longmemeval_s_cleaned` · gpt-oss notes, N=500 (2026-06-30)

Ran openclaw (`bench/longmemeval-notes.ts`, `nomic-embed-text-v1.5`, depth=40) and TagGraph
(`offline_eval.py`, depth=40) over the **identical** 5W notes. Session-level recall, matched
metric. Full result + fairness verification: `wiki/longmemeval-openclaw-vs-taggraph-same-notes.md`.

| question_type | openclaw r@1 | openclaw r@5 | TagGraph r@1 | TagGraph r@5 |
|---|---|---|---|---|
| **overall** | **49.3** | **82.5** | **12.1** | **41.8** |
| single-session-user | 82.9 | 97.1 | 25.7 | 64.3 |
| single-session-preference | 73.3 | 93.3 | 16.7 | 43.3 |
| multi-session | 35.9 | 94.3 | 6.6 | 39.3 |
| knowledge-update | 46.2 | 89.7 | 12.8 | 51.3 |
| temporal-reasoning | 33.6 | 62.6 | 8.6 | 30.0 |
| single-session-assistant | 67.9 | 67.9 | 12.5 | 33.9 |

**Verdict: H2 (algorithm-bound) confirmed; H1 rejected.** On identical extracted notes, openclaw
dense retrieval beats TagGraph on **every** question type (~2× recall@5 overall, ~4× recall@1).
TagGraph's best type (single-session-user 64.3) sits below openclaw's worst (temporal-reasoning
62.6). A final whole-feature review reproduced every number from source and confirmed metric
parity is exact (shared `map_notes_to_sessions`; empty-map cases score 0 symmetrically) — the gap
is **not an artifact**.

**Root cause:** TagGraph retrieval is **pure-lexical** (`tag_graph/retrieval.py`: tag-token match
+ keyword substring overlap, no embeddings) vs openclaw's dense cosine. On a paraphrase-heavy
benchmark, dense > lexical is the expected IR outcome. This localizes the deficit to the lexical
retrieval and motivates the **hybrid (structure + dense, RRF)** follow-up in §7.3 rather than
abandoning structure. openclaw's weakest types (temporal-reasoning, single-session-assistant —
the latter flat across k, a hard representation miss) are where structure is most likely to add
value.

---

## 2. Scope (decided)

- **Experiment B — controlled, same-corpus.** All engines (TagGraph, openclaw, Neo4j GraphRAG,
  and the §7.1 baselines) index the **same TagGraph pre-extracted `.md` notes**.
  (Native-vs-native, Experiment A, is explicitly out of scope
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
            TagGraph (tag/ontology walk)  and  Neo4j GraphRAG (entity multi-hop)
                          land where on this line — and relative to each other?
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

Recommended order: this spec's controlled retrieval (TagGraph vs openclaw) → **U6 Neo4j
GraphRAG** (§7.2) → **U4 BM25 + U5 dense baselines** → LLM-judge metric → extraction ablation
→ LoCoMo.

### 7.2 Neo4j GraphRAG engine (U6 — third engine under study)

**Why.** TagGraph and Neo4j are *both* graph retrievers but differ in algorithm: TagGraph
walks a tag→topic→file graph weighted by ontology distance plus a keyword content score;
Neo4j builds an **entity property graph** and does **Cypher variable-length multi-hop
traversal** over entity co-occurrence. Including it answers not just "graph vs dense" but
"*which* graph retrieval wins on the same memory."

**Fairness alignment (same as §6).** Indexes the **exact same per-case note corpus**
(`ontology.md` excluded), uses the **same session-level scoring** (note hit → U1 mapping →
dedup → recall@1/5/10, MRR, depth=40→k), and emits the **same `report.json` schema** U3
consumes. Pure Python plus a **local Dockerized Neo4j**; no openclaw dependency. **No
embeddings** (pure symbolic) — matching its GraphRAG identity and keeping it a clean foil to
the dense engines.

**Units.**
- `references/evaluations/baselines/neo4j_graphrag_baseline.py` — runnable bench, parallel to
  U4/U5: build graph from a case's notes → query → ranked note hits → `report.json`.
- `src/methods/neo4j_graph/` — reusable module (`schema.py`, `retrieval.py`, `driver.py`,
  `graph.py`) so the engine can later also be wired into `src/main.py:get_backend()` as
  backend `"neo4j"` (a `Base` subclass), mirroring how TagGraph serves both interfaces.

**Graph schema** (built from the same 5W notes; **reuse** `tag_graph.models.Note/FiveWs` and
`tag_graph.canonical.normalize_tag/CATEGORIES` so the entities are identical to TagGraph's):
- `(:Note {id, session_id, date, turn, content})` — one 5W note; `id` = note filename
- `(:Entity {name, category})` — `category ∈ {who, what, when, where, why}`
- `(:Note)-[:MENTIONS {category}]->(:Entity)`
- `(:Entity)-[:CO_OCCURS]->(:Entity)` — same-note co-occurrence; drives multi-hop
- constraints: unique `Note(id)`, unique `Entity(name,category)`; optional full-text index on
  `Note.content` for the content fallback

**Retrieval** (per question → ranked note hits):
1. extract query entities — **reuse** `tag_graph.retrieval.extract_tags_from_query` (identical
   query-side extraction → no unfair query-parsing advantage)
2. match seed `Entity` nodes
3. variable-length traversal: `(seed)-[:CO_OCCURS*0..2]-(e)<-[:MENTIONS]-(n:Note)`
4. `score(note) = Σ matched-entity weight × hop-distance decay` (shorter path → higher); plus
   an optional full-text content score as a safety net (default **on**)
5. rank all notes, take top `depth=40` → emit ranked note filenames → U1 mapping → dedup →
   recall@k. (Scoring formula is a knob — see Open Question 4.)

**Infra.**
- `docker-compose.yml` → `neo4j:5-community` (bolt `7687` / browser `7474`), named volume for
  persistence.
- `neo4j` Python driver added to `src/requirements.txt`; connection from `.env`
  (`NEO4J_URI` / `NEO4J_USER` / `NEO4J_PASSWORD`).
- **Per-case isolation:** wipe between cases (`MATCH (n) DETACH DELETE n`) or a per-case label,
  mirroring the bench's per-case memory reset.

**Testing.**
- unit: schema upsert idempotency; multi-hop Cypher returns expected notes on a toy graph;
  query-entity extraction parity with TagGraph.
- integration: small corpus → build → query → ranked note ids; assert `report.json` matches the
  U3 schema.
- eval: same `(dataset, model)` frozen notes → TagGraph CSV + openclaw report + Neo4j report,
  folded by U3 into one per-question-type table.

### 7.3 Hybrid TagGraph = structure + dense (RRF) — U7

**Motivation (from the §1 result):** TagGraph loses because its retrieval is pure-lexical. The
hybrid adds a dense signal *to the same engine* and asks: **does structure + dense beat dense
alone, and does it close openclaw's weak types (temporal-reasoning, single-session-assistant)?**
This is the direction most likely to turn a loss into a contribution.

**Design — Reciprocal Rank Fusion (primary):**
- Add a **dense scorer** inside `tag_graph/retrieval.py`: embed each note once with the *same*
  `nomic-embed-text-v1.5` (LM Studio), embed the query, rank notes by cosine. Cache note vectors
  per case (they don't change) so only the query is embedded at search time.
- Keep TagGraph's existing lexical/graph score unchanged as the second ranked list.
- **Fuse by RRF:** `score(note) = Σ_r 1/(K + rank_r(note))` over the two rankers (lexical, dense),
  `K=60` (standard). RRF needs no score calibration between the two very different scales — the
  reason to prefer it over a weighted sum for the first result.
- Everything downstream is unchanged: file-level depth 40 → dedup to sessions → recall@1/5/10,
  MRR. **Runs through the existing `offline_eval.py`** with a `--retrieval hybrid` switch, so it
  emits an `offline_eval_hybrid_<model>.csv` directly comparable to the TagGraph/openclaw columns
  and foldable by U3 into the same table.
- **YAGNI:** weighted-sum fusion and the graph-expansion variant (design (c)) are *not* in the
  first pass — only added if RRF fails to close the temporal/assistant gap.

**Units:**
- **U7a** dense scorer + note-vector cache (new module `tag_graph/dense.py`), unit-tested on a
  toy corpus (query closer to note A than note B ⇒ A ranks first).
- **U7b** RRF fusion + `--retrieval {lexical,dense,hybrid}` switch in `offline_eval.py` / the
  TagGraph retrieval path; unit test: fusing two known rankings yields the known RRF order.
- Eval run: hybrid over the same gpt-oss notes, N=500 → CSV → U3 4-column table.

**Success criterion:** hybrid overall recall@5 > openclaw's 82.5, OR hybrid > openclaw on
temporal-reasoning / single-session-assistant specifically (the "structure helps where dense
fails" story). Either is a reportable win; neither means RRF is insufficient → try variant (c).

### 7.4 QA answer accuracy (LLM-judge) — U8  *(models pending confirmation)*

Replaces the weak `token_f1 / exact_match` in `offline_eval.py` with **LongMemEval-style
LLM-judge correctness**, run identically for **all** retrievers (openclaw, TagGraph, hybrid) so the
story becomes "answer accuracy vs retrieval recall vs token cost," not recall alone.

- Reuse the existing QA path (top-k retrieved sessions → context → answerer LLM → answer).
- **Answerer (proposed):** local `qwen2.5-14b-instruct` via LM Studio — fixed across all
  retrievers, free, reproducible.
- **Judge (proposed):** `gemini-3.5-flash` — external, strong-enough, cheap; a local model judging
  local output is less credible for the paper. *Pending user confirmation (could be local or NRP).*
- **U8** unit = judge-scoring function (prompt + parse of a strict yes/no correctness verdict),
  unit-tested on fixed (question, gold, predicted) triples with a stubbed LLM; eval writes an
  `answer_correct` column alongside recall, aggregated per question_type.
- Retrieval-only recall stays the primary metric; QA accuracy is the complementary story.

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
4. **Neo4j scoring formula (§7.2):** default is hit-count × hop-distance decay + optional
   full-text content fallback. Alternative: pure shortest-path ranking with **no** content
   score (a stricter "graph-only" reading). (Default: hit-count × hop-decay + FTS fallback;
   keep pure-shortest-path as a recorded ablation knob.)
5. **Neo4j max hop depth (§7.2):** `CO_OCCURS*0..2` (2 hops) as default. Deeper risks recall
   noise + latency. (Default: 2; sweep {1,2,3} as an ablation if recall plateaus.)
