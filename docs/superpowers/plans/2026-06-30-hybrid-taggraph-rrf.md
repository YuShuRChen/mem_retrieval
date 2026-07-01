# Hybrid TagGraph (RRF) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a dense-retrieval signal to TagGraph and fuse it with the existing lexical/graph signal via Reciprocal Rank Fusion (RRF), exposed through `offline_eval.py --retrieval {lexical,dense,hybrid}`, producing a 4th column directly comparable to the existing openclaw-vs-TagGraph table.

**Architecture:** A `DenseScorer` (U7a) embeds each case's notes + the query with the same `nomic-embed-text-v1.5` via LM Studio and ranks notes by cosine. `rrf_fuse` (U7b) merges the lexical ranking (from the untouched `retrieve()`) and the dense ranking by rank position only. `offline_eval.py` gains a `--retrieval` switch that dispatches to lexical (current), dense (bare-semantic baseline), or hybrid, then runs the *identical* session-level scoring (depth→dedup→recall) so the CSV is comparable.

**Tech Stack:** Python 3, `numpy` (installed), `openai` SDK (installed, used for LM Studio embeddings), stdlib `unittest`. No pytest.

## Global Constraints

- **Embedder:** `text-embedding-nomic-embed-text-v1.5` via LM Studio `http://localhost:1234/v1` (OpenAI-compatible `/embeddings`, 768-d). Same model as the openclaw run — required for comparability. LM Studio must be running with it loaded.
- **RRF:** `score(item) = Σ_ranker 1/(K + rank_in_that_ranker)`, `K=60` (standard). Rank is 1-indexed. An item absent from a ranker contributes 0. **Rank-only — never mix the raw lexical score and cosine score.**
- **Corpus / mapping identity:** dense embeds notes from the **kg file-node `content`** (same note paths lexical uses), so `Path(hit.path).name` → session mapping is byte-identical to the lexical path. Never change how sessions are mapped.
- **Metric parity:** hybrid/dense return `List[RetrievalHit]` (`.path`, `.score`) consumed by the **existing** offline_eval scoring — depth=`--retrieval-depth` (40) → dedup to sessions → recall@1/3/5, MRR. Do not re-implement scoring.
- **Tests:** stdlib `unittest` in `tests/tag_graph/`. Unit tests inject a **stub embedder** (deterministic vectors) — no network in unit tests. Run: `python3 -m unittest tests.tag_graph.<mod> -v`.
- **`dense.py`/`hybrid.py` are tracked** (`src/` is not gitignored). `offline_eval.py` is in the gitignored archive — commit with `git add -f`.
- **Out of scope:** QA/LLM-judge (U8, separate plan); Neo4j (U6); weighted-sum fusion and graph-expansion variant (only if RRF fails to close the gap).

---

## File Structure

| File | Responsibility |
|---|---|
| `src/methods/tag_graph/dense.py` (create) | U7a — `DenseScorer` (index notes, rank query by cosine) + `make_lmstudio_embedder`. |
| `tests/tag_graph/test_dense.py` (create) | U7a unit test (stub embedder). |
| `src/methods/tag_graph/hybrid.py` (create) | U7b — `rrf_fuse` + `hybrid_search` / `dense_search` returning `List[RetrievalHit]`. |
| `tests/tag_graph/test_hybrid.py` (create) | U7b unit test. |
| `references/evaluations/offline_eval.py` (modify) | `--retrieval` switch, per-case DenseScorer build, output naming. |
| `eval/results/openclaw_notes/` (output) | hybrid CSV + updated comparison table. |

---

## Task 1: U7a — DenseScorer + LM Studio embedder

**Files:**
- Create: `src/methods/tag_graph/dense.py`
- Test: `tests/tag_graph/test_dense.py`

**Interfaces:**
- Produces:
  - `DenseScorer(embed_fn: Callable[[List[str]], List[List[float]]])` with `.index(notes: Dict[str,str]) -> None` and `.rank(query: str) -> List[str]` (note paths, cosine-desc).
  - `make_lmstudio_embedder(model: str, base_url: str, api_key: str = "lm-studio", batch: int = 64) -> Callable[[List[str]], List[List[float]]]`.
- Consumed by: Task 2 (`dense_search`), Task 3 (offline_eval).

- [ ] **Step 1: Write the failing test**

```python
# tests/tag_graph/test_dense.py
import unittest
from src.methods.tag_graph.dense import DenseScorer


def _stub_embed(texts):
    # Deterministic 2-D vectors: map by keyword so cosine ordering is predictable.
    table = {"cat": [1.0, 0.0], "dog": [0.9, 0.1], "car": [0.0, 1.0]}
    out = []
    for t in texts:
        for kw, v in table.items():
            if kw in t:
                out.append(v)
                break
        else:
            out.append([0.5, 0.5])
    return out


class DenseScorerTest(unittest.TestCase):
    def test_ranks_notes_by_cosine_to_query(self):
        scorer = DenseScorer(_stub_embed)
        scorer.index({"n_cat.md": "a cat", "n_car.md": "a car"})
        ranked = scorer.rank("cat")
        self.assertEqual(ranked[0], "n_cat.md")   # cat-note first
        self.assertEqual(ranked[1], "n_car.md")

    def test_rank_returns_all_indexed_paths(self):
        scorer = DenseScorer(_stub_embed)
        scorer.index({"a.md": "cat", "b.md": "dog", "c.md": "car"})
        self.assertEqual(set(scorer.rank("dog")), {"a.md", "b.md", "c.md"})


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /Users/ambery/mem_retrieval && python3 -m unittest tests.tag_graph.test_dense -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.methods.tag_graph.dense'`.

- [ ] **Step 3: Write minimal implementation**

```python
# src/methods/tag_graph/dense.py
"""Dense (embedding) scorer for TagGraph notes.

Embeds each note's content + the query with the SAME embedding model used by
the openclaw notes bench (nomic-embed-text-v1.5 via LM Studio), then ranks
notes by cosine similarity. The embedder is injected so the ranking logic is
unit-testable without a network.
"""
from typing import Callable, Dict, List

import numpy as np

Embedder = Callable[[List[str]], List[List[float]]]


class DenseScorer:
    def __init__(self, embed_fn: Embedder):
        self._embed = embed_fn
        self._paths: List[str] = []
        self._mat: np.ndarray = np.zeros((0, 0))

    def index(self, notes: Dict[str, str]) -> None:
        """notes: {note_path: note_content}. Embeds once; call per case."""
        self._paths = list(notes.keys())
        if not self._paths:
            self._mat = np.zeros((0, 0))
            return
        vecs = self._embed([notes[p] for p in self._paths])
        self._mat = _normalize(np.asarray(vecs, dtype=np.float32))

    def rank(self, query: str) -> List[str]:
        if not self._paths:
            return []
        q = _normalize(np.asarray(self._embed([query]), dtype=np.float32))[0]
        sims = self._mat @ q  # cosine (rows already unit-normalized)
        order = np.argsort(-sims)  # descending
        return [self._paths[i] for i in order]


def _normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=-1, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms


def make_lmstudio_embedder(
    model: str,
    base_url: str = "http://localhost:1234/v1",
    api_key: str = "lm-studio",
    batch: int = 64,
) -> Embedder:
    from openai import OpenAI

    client = OpenAI(base_url=base_url, api_key=api_key)

    def embed(texts: List[str]) -> List[List[float]]:
        out: List[List[float]] = []
        for i in range(0, len(texts), batch):
            resp = client.embeddings.create(model=model, input=texts[i:i + batch])
            out.extend(d.embedding for d in resp.data)
        return out

    return embed
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd /Users/ambery/mem_retrieval && python3 -m unittest tests.tag_graph.test_dense -v`
Expected: PASS (2 tests).

- [ ] **Step 5: Smoke the real embedder against LM Studio (3 notes)**

Run:
```bash
cd /Users/ambery/mem_retrieval && python3 -c "
from src.methods.tag_graph.dense import DenseScorer, make_lmstudio_embedder
e = make_lmstudio_embedder('text-embedding-nomic-embed-text-v1.5')
s = DenseScorer(e); s.index({'p_paris.md':'The capital of France is Paris','p_dog.md':'I adopted a golden retriever'})
print(s.rank('Where is the Eiffel Tower?'))"
```
Expected: prints `['p_paris.md', 'p_dog.md']` (Paris note ranks first). If it errors on connection, confirm LM Studio is serving the embedding model.

- [ ] **Step 6: Commit**

```bash
cd /Users/ambery/mem_retrieval && git add src/methods/tag_graph/dense.py tests/tag_graph/test_dense.py && git commit -m "feat(tag_graph): dense embedding scorer (nomic via LM Studio)"
```

---

## Task 2: U7b — RRF fusion + hybrid/dense search

**Files:**
- Create: `src/methods/tag_graph/hybrid.py`
- Test: `tests/tag_graph/test_hybrid.py`

**Interfaces:**
- Consumes: `DenseScorer` (Task 1); `engine.search(query, k) -> List[RetrievalHit]` (existing `GraphEngine`); `RetrievalHit` from `.models`.
- Produces:
  - `rrf_fuse(rankings: List[List[str]], k_rrf: int = 60) -> Dict[str, float]` — path → fused score.
  - `dense_search(dense_scorer, query, k, depth=200) -> List[RetrievalHit]`.
  - `hybrid_search(engine, dense_scorer, query, k, depth=200, k_rrf=60) -> List[RetrievalHit]`.

- [ ] **Step 1: Write the failing test**

```python
# tests/tag_graph/test_hybrid.py
import unittest
from src.methods.tag_graph.hybrid import rrf_fuse, dense_search, hybrid_search
from src.methods.tag_graph.models import RetrievalHit


class _FakeEngine:
    def __init__(self, ranking):
        self._ranking = ranking
    def search(self, query, k):
        return [RetrievalHit(path=p, score=float(len(self._ranking) - i))
                for i, p in enumerate(self._ranking)][:k]


class _FakeDense:
    def __init__(self, ranking):
        self._ranking = ranking
    def rank(self, query):
        return list(self._ranking)


class RrfTest(unittest.TestCase):
    def test_rrf_rewards_agreement(self):
        # A is 1st in both lists -> highest fused score.
        fused = rrf_fuse([["A", "B", "C"], ["A", "C", "B"]], k_rrf=60)
        top = max(fused, key=fused.get)
        self.assertEqual(top, "A")
        # exact value: 1/61 + 1/61
        self.assertAlmostEqual(fused["A"], 2 / 61)

    def test_absent_item_scores_from_one_list_only(self):
        fused = rrf_fuse([["A"], ["B"]], k_rrf=60)
        self.assertAlmostEqual(fused["A"], 1 / 61)
        self.assertAlmostEqual(fused["B"], 1 / 61)

    def test_hybrid_search_returns_retrievalhits_fused(self):
        eng = _FakeEngine(["x.md", "y.md"])      # lexical likes x
        dense = _FakeDense(["y.md", "x.md"])      # dense likes y
        hits = hybrid_search(eng, dense, query="q", k=2, depth=10)
        self.assertEqual({h.path for h in hits}, {"x.md", "y.md"})
        self.assertTrue(all(isinstance(h, RetrievalHit) for h in hits))
        # scores are descending
        self.assertGreaterEqual(hits[0].score, hits[1].score)

    def test_dense_search_wraps_ranking_as_hits(self):
        dense = _FakeDense(["a.md", "b.md", "c.md"])
        hits = dense_search(dense, query="q", k=2)
        self.assertEqual([h.path for h in hits], ["a.md", "b.md"])


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /Users/ambery/mem_retrieval && python3 -m unittest tests.tag_graph.test_hybrid -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.methods.tag_graph.hybrid'`.

- [ ] **Step 3: Write minimal implementation**

```python
# src/methods/tag_graph/hybrid.py
"""Reciprocal Rank Fusion of TagGraph's lexical ranking with a dense ranking.

RRF uses rank position only (never the raw scores), so the incompatible
lexical-vs-cosine scales need no calibration. Both search helpers return
List[RetrievalHit] so offline_eval's existing session-level scoring consumes
them unchanged.
"""
from typing import Dict, List

from .models import RetrievalHit


def rrf_fuse(rankings: List[List[str]], k_rrf: int = 60) -> Dict[str, float]:
    scores: Dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k_rrf + rank)
    return scores


def dense_search(dense_scorer, query: str, k: int, depth: int = 200) -> List[RetrievalHit]:
    ranked = dense_scorer.rank(query)[:depth]
    n = len(ranked)
    return [RetrievalHit(path=p, score=float(n - i)) for i, p in enumerate(ranked)][:k]


def hybrid_search(engine, dense_scorer, query: str, k: int,
                  depth: int = 200, k_rrf: int = 60) -> List[RetrievalHit]:
    lexical_ranking = [h.path for h in engine.search(query, k=depth)]
    dense_ranking = dense_scorer.rank(query)[:depth]
    fused = rrf_fuse([lexical_ranking, dense_ranking], k_rrf=k_rrf)
    ordered = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)
    return [RetrievalHit(path=p, score=s) for p, s in ordered[:k]]
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd /Users/ambery/mem_retrieval && python3 -m unittest tests.tag_graph.test_hybrid -v`
Expected: PASS (4 tests).

- [ ] **Step 5: Commit**

```bash
cd /Users/ambery/mem_retrieval && git add src/methods/tag_graph/hybrid.py tests/tag_graph/test_hybrid.py && git commit -m "feat(tag_graph): RRF fusion + hybrid/dense search helpers"
```

---

## Task 3: Wire `--retrieval` into offline_eval.py + smoke

**Files:**
- Modify: `references/evaluations/offline_eval.py`
- Consumes: Tasks 1–2, and the U1 mapping (already produced) — but offline_eval maps sessions itself via `map_notes_to_sessions`, so no mapping file is needed here.

**Interfaces:** adds CLI `--retrieval {lexical,dense,hybrid}` (default `lexical`), `--embed-model`, `--embed-url`, `--rrf-k`; output CSV names encode the mode.

- [ ] **Step 1: Add the CLI args**

In `references/evaluations/offline_eval.py`, in `main()` after the existing `--llm` arg block, add:

```python
    parser.add_argument("--retrieval", default="lexical",
                        choices=["lexical", "dense", "hybrid"],
                        help="Retrieval method: lexical (TagGraph graph walk), "
                             "dense (nomic cosine over notes), hybrid (RRF of both).")
    parser.add_argument("--embed-model", default="text-embedding-nomic-embed-text-v1.5",
                        help="Embedding model for dense/hybrid (LM Studio).")
    parser.add_argument("--embed-url", default="http://localhost:1234/v1",
                        help="OpenAI-compatible embeddings base URL.")
    parser.add_argument("--rrf-k", type=int, default=60, help="RRF K constant.")
```

- [ ] **Step 2: Name the output CSV by retrieval mode**

Replace the output-naming block:

```python
    if args.output == "src/evaluations/results/offline_eval.csv":
        model_name = preextracted_root.name
        if model_name:
            output_path = output_path.parent / f"offline_eval_{model_name}.csv"
```

with:

```python
    if args.output == "src/evaluations/results/offline_eval.csv":
        model_name = preextracted_root.name
        if model_name:
            tag = "" if args.retrieval == "lexical" else f"{args.retrieval}_"
            output_path = output_path.parent / f"offline_eval_{tag}{model_name}.csv"
```

- [ ] **Step 3: Build a per-case DenseScorer and dispatch the search**

Locate the retrieval block in the per-case loop:

```python
            tg = TagGraph(storage_dir=case_dir, llm=None)

            # 2. Build note -> session_id map
            note_to_session = map_notes_to_sessions(case, case_dir)

            # 3. Retrieve matching turns. ...
            hits = tg.engine.search(case.question, k=max(args.retrieval_depth, args.k))
```

Replace **only** the `hits = tg.engine.search(...)` line with a dispatch:

```python
            if args.retrieval == "lexical":
                hits = tg.engine.search(case.question, k=max(args.retrieval_depth, args.k))
            else:
                from src.methods.tag_graph.dense import DenseScorer
                from src.methods.tag_graph.hybrid import dense_search, hybrid_search
                notes = {n: d.get("content", "")
                         for n, d in tg.engine.kg.nodes(data=True) if d.get("kind") == "file"}
                dense_scorer = DenseScorer(_EMBED_FN)
                dense_scorer.index(notes)
                depth = max(args.retrieval_depth, args.k)
                if args.retrieval == "dense":
                    hits = dense_search(dense_scorer, case.question, k=depth, depth=depth)
                else:  # hybrid
                    hits = hybrid_search(tg.engine, dense_scorer, case.question,
                                         k=depth, depth=depth, k_rrf=args.rrf_k)
```

- [ ] **Step 4: Build the embedder once (module-level, before the loop)**

Immediately after `llm = get_llm_client(...)` in `main()`, add:

```python
    global _EMBED_FN
    _EMBED_FN = None
    if args.retrieval in ("dense", "hybrid"):
        from src.methods.tag_graph.dense import make_lmstudio_embedder
        _EMBED_FN = make_lmstudio_embedder(args.embed_model, base_url=args.embed_url)
```

And declare `_EMBED_FN = None` at module top (below imports) so the reference resolves.

- [ ] **Step 5: Smoke hybrid on 3 cases (LM Studio must be up)**

Run:
```bash
cd /Users/ambery/mem_retrieval && python3 references/evaluations/offline_eval.py \
  --dataset benchmark/longmemeval/longmemeval_s_cleaned.json \
  --preextracted-dir data/longmemeval/longmemeval_s_cleaned/tag_graph/openai/gpt-oss \
  --retrieval hybrid --retrieval-depth 40 --llm dummy --limit 3 \
  --output references/evaluations/results/offline_eval_hybrid_gpt-oss.csv
```
Expected: prints an `OFFLINE EVALUATION SUMMARY (N = 3)` with non-zero recall values; CSV written with 3 rows. Compare against a `--retrieval lexical --limit 3` run — hybrid recall should be ≥ lexical on the same 3 cases (sanity, not proof).

- [ ] **Step 6: Commit**

```bash
cd /Users/ambery/mem_retrieval && git add -f references/evaluations/offline_eval.py && git commit -m "feat(eval): --retrieval {lexical,dense,hybrid} switch in offline_eval"
```

---

## Task 4: Full hybrid run (gpt-oss, N=500) + fold into comparison

**Files:**
- Output: `references/evaluations/results/offline_eval_hybrid_gpt-oss.csv`, updated `eval/results/openclaw_notes/compare_*.md`
- Modify: `wiki/longmemeval-openclaw-vs-taggraph-same-notes.md` (add hybrid column + read)

**Interfaces:** consumes Tasks 1–3 + existing openclaw report + TagGraph CSV. Runbook; no new code.

- [ ] **Step 1: Run hybrid full 500 (LM Studio up; ~2h — embeds all notes)**

```bash
cd /Users/ambery/mem_retrieval && python3 references/evaluations/offline_eval.py \
  --dataset benchmark/longmemeval/longmemeval_s_cleaned.json \
  --preextracted-dir data/longmemeval/longmemeval_s_cleaned/tag_graph/openai/gpt-oss \
  --retrieval hybrid --retrieval-depth 40 --llm dummy \
  --output references/evaluations/results/offline_eval_hybrid_gpt-oss.csv \
  2>&1 | tee eval/results/openclaw_notes/run_hybrid_gpt-oss_n500.log
```
Expected: `OFFLINE EVALUATION SUMMARY (N = 500)`; CSV with 500 rows.

- [ ] **Step 2: Also run dense-only (bare-semantic baseline, same corpus)**

```bash
cd /Users/ambery/mem_retrieval && python3 references/evaluations/offline_eval.py \
  --dataset benchmark/longmemeval/longmemeval_s_cleaned.json \
  --preextracted-dir data/longmemeval/longmemeval_s_cleaned/tag_graph/openai/gpt-oss \
  --retrieval dense --retrieval-depth 40 --llm dummy \
  --output references/evaluations/results/offline_eval_dense_gpt-oss.csv
```
Expected: 500-row CSV. (This is the "plain dense over the same notes" reference point — dense here is note-level, vs openclaw's chunk-level.)

- [ ] **Step 3: Verify before drawing conclusions**

```bash
cd /Users/ambery/mem_retrieval && python3 - <<'PY'
import csv
for name in ["", "hybrid_", "dense_"]:
    p=f"references/evaluations/results/offline_eval_{name}gpt-oss.csv"
    try:
        rows=list(csv.DictReader(open(p)))
    except FileNotFoundError:
        print(name or "lexical", "MISSING"); continue
    n=len(rows)
    r5=sum(float(r["recall_at_5"]) for r in rows)/n
    print((name or "lexical").rstrip("_"), f"N={n} recall@5={r5:.3f}")
PY
```
Expected: three lines (lexical ~0.418, dense ~?, hybrid ~?), all N=500. Confirms the runs completed and are comparable.

- [ ] **Step 4: Update the wiki with the hybrid/dense columns**

Edit `wiki/longmemeval-openclaw-vs-taggraph-same-notes.md`: add hybrid and dense recall@1/5 columns to the §1 table (per question_type, using `compare_openclaw_taggraph.py`-style means over the new CSVs), and write the verdict against the §7.3 success criterion (hybrid overall recall@5 > openclaw 82.5, OR hybrid > openclaw on temporal-reasoning / single-session-assistant). State plainly whether RRF closed the gap; if not, note the graph-expansion variant (design (c)) as the next lever.

- [ ] **Step 5: Commit**

```bash
cd /Users/ambery/mem_retrieval && git add -f references/evaluations/results/offline_eval_hybrid_gpt-oss.csv references/evaluations/results/offline_eval_dense_gpt-oss.csv && git add wiki/longmemeval-openclaw-vs-taggraph-same-notes.md && git commit -m "eval(hybrid): RRF + dense columns vs openclaw/TagGraph (s_cleaned gpt-oss, N=500)"
```

---

## Self-Review

- **Spec coverage (design §7.3):** dense scorer (U7a) → Task 1; RRF + fusion (U7b) → Task 2; `--retrieval hybrid` through existing `offline_eval.py` → Task 3; comparable CSV + success-criterion read → Task 4. Dense-only mode additionally supplies the §7.1 "plain-dense" reference point. **No §7.3 gap.**
- **Placeholder scan:** all code steps carry complete code; run commands have exact paths + expected output. None.
- **Type consistency:** `DenseScorer.index/rank` and `make_lmstudio_embedder` signatures match across Tasks 1→2→3. `rrf_fuse` returns `Dict[str,float]`; `hybrid_search`/`dense_search` return `List[RetrievalHit]` consumed by offline_eval's existing `Path(hit.path).name` + `hit.score` scoring. `_EMBED_FN` module global declared (Step 4) before use (Step 3).
