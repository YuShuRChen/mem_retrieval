# openclaw-on-notes Controlled Retrieval — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the existing openclaw TS bench index the **same TagGraph pre-extracted `.md` notes**, score retrieval at **session level using offline_eval's recall definition**, and emit numbers directly comparable to TagGraph's `offline_eval_*.csv`.

**Architecture:** A Python emitter (U1) writes a `{question_id: {note_filename: session_id}}` mapping by reusing `offline_eval.map_notes_to_sessions`. A pure TS scoring module (U2a) converts note-level hits → deduped session list → `recall@k / MRR` with the *exact* offline_eval metric. A new bench harness (U2b), copied from `bench/longmemeval.ts`, ingests the note dir instead of raw sessions and scores via U2a. A Python comparator (U3) folds the openclaw `report.json` and the TagGraph CSV into one table.

**Tech Stack:** Python 3 (stdlib `unittest`, `json`, `csv`); TypeScript via `pnpm exec tsx` (Node ≥22.16, `node:test`); openclaw memory engine + LM Studio (`nomic-embed-text-v1.5`) — already installed in `~/openclaw-memory-bench/openclaw-src`.

## Global Constraints

- **Metric definition (verbatim from spec §6):** session-level `recall@k = |set(retrieved[:k]) ∩ gold| / |gold|`, `mrr = 1/rank_of_first_gold`. This is `references/evaluations/metrics.py:recall_at_k/mrr`. Do **not** reuse the native bench's `rank<=k` hit@k summarize().
- **Retrieval depth:** call `search` with `maxResults = 40` (`RETRIEVAL_DEPTH`), dedup to sessions, then score `@1/@5/@10`. Mirrors `offline_eval.py`'s depth/k decoupling.
- **Embedding model:** `text-embedding-nomic-embed-text-v1.5` via LM Studio at `http://localhost:1234` (LM Studio must be running with that model loaded).
- **Corpus is identical & read-only:** never modify files under `data/.../tag_graph/...`; the bench copies notes into a scratch `memoryDir`, excluding `ontology.md`.
- **Per-case isolation:** wipe `memoryDir` + sqlite index between cases (the source bench already does this).
- **Repo note:** `references/` and `data/` are **gitignored** (see `.gitignore`). U1/U3 live in `references/evaluations/` for import-reuse and will NOT be committed; the design doc (tracked, in `docs/`) is the system of record. The TS bench (U2) lives in the external `~/openclaw-memory-bench/openclaw-src/bench/` repo and is committed there.
- **Out of scope for this plan:** BM25 (U4), plain-dense (U5), Neo4j GraphRAG (U6), LLM-judge QA. Separate plans.

---

## File Structure

| File | Responsibility |
|---|---|
| `references/evaluations/emit_note_session_map.py` (create) | U1 — emit note→session mapping JSON per (dataset, model). |
| `references/evaluations/test_emit_note_session_map.py` (create) | U1 unit test (stdlib unittest). |
| `~/openclaw-memory-bench/openclaw-src/bench/notes-scoring.ts` (create) | U2a — pure scoring: `hitsToSessions`, `recallAtK`, `mrr`. |
| `~/openclaw-memory-bench/openclaw-src/bench/notes-scoring.test.ts` (create) | U2a unit test (node:test). |
| `~/openclaw-memory-bench/openclaw-src/bench/longmemeval-notes.ts` (create) | U2b — bench harness: ingest notes, search depth 40, score via U2a. |
| `references/evaluations/compare_openclaw_taggraph.py` (create) | U3 — fold openclaw report.json + TagGraph CSV → comparison table. |
| `references/evaluations/test_compare_openclaw_taggraph.py` (create) | U3 unit test for the parser/aggregator. |
| `eval/results/openclaw_notes/` (create dir, output) | openclaw `report.json` + comparison tables land here. |

---

## Task 1: U1 — note→session mapping emitter (Python)

**Files:**
- Create: `references/evaluations/emit_note_session_map.py`
- Test: `references/evaluations/test_emit_note_session_map.py`

**Interfaces:**
- Consumes: `offline_eval.map_notes_to_sessions(case, case_dir) -> Dict[str,str]`; `longmemeval_loader.load_dataset(path) -> List[TestCase]` (each has `.question_id`, `.sessions`, `.answer_session_ids`).
- Produces: `build_mapping(cases, preextracted_root: Path) -> Dict[str, Dict[str,str]]` returning `{question_id: {note_filename: session_id}}`; CLI writing that dict as JSON.

- [ ] **Step 1: Write the failing test**

```python
# references/evaluations/test_emit_note_session_map.py
import sys, unittest
from pathlib import Path
from datetime import date

_HERE = Path(__file__).resolve().parent
for _p in (str(_HERE.parent.parent), str(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from emit_note_session_map import build_mapping


class _FakeSession:
    def __init__(self, sid, dt):
        self.session_id = sid
        self._dt = dt
    def as_datetime(self):
        from datetime import datetime
        return datetime(2023, 5, 24, self._dt)
    def as_date(self):
        return date(2023, 5, 24)
    @property
    def turns(self):
        return ["u", "a"]  # one user/assistant pair -> turn 001


class _FakeCase:
    def __init__(self, qid, sessions):
        self.question_id = qid
        self.sessions = sessions


class BuildMappingTest(unittest.TestCase):
    def test_maps_note_prefix_to_session(self):
        tmp = Path(self._mkcase())
        case = _FakeCase("q1", [_FakeSession("sess-A", 10)])
        mapping = build_mapping([case], tmp)
        # the single note file 2023-05-24-001-*.md must map to sess-A
        self.assertEqual(mapping["q1"]["2023-05-24-001-foo.md"], "sess-A")
        self.assertNotIn("ontology.md", mapping["q1"])

    def _mkcase(self):
        import tempfile
        root = Path(tempfile.mkdtemp())
        cdir = root / "q1"
        cdir.mkdir(parents=True)
        (cdir / "2023-05-24-001-foo.md").write_text("# note", encoding="utf-8")
        (cdir / "ontology.md").write_text("", encoding="utf-8")
        return str(root)


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /Users/ambery/mem_retrieval && python3 -m unittest references.evaluations.test_emit_note_session_map -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'emit_note_session_map'`.

- [ ] **Step 3: Write minimal implementation**

```python
# references/evaluations/emit_note_session_map.py
"""Emit {question_id: {note_filename: session_id}} for a pre-extracted note tree.

Reuses offline_eval.map_notes_to_sessions so the openclaw notes-bench scores
against the exact same note->session mapping that TagGraph's offline_eval uses.
"""
import sys
import json
import argparse
from pathlib import Path
from typing import Dict, List

_HERE = Path(__file__).resolve().parent
for _p in (str(_HERE.parent.parent), str(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from offline_eval import map_notes_to_sessions
from longmemeval_loader import load_dataset


def build_mapping(cases: List, preextracted_root: Path) -> Dict[str, Dict[str, str]]:
    out: Dict[str, Dict[str, str]] = {}
    for case in cases:
        case_dir = preextracted_root / case.question_id
        if not case_dir.is_dir():
            continue
        out[case.question_id] = map_notes_to_sessions(case, case_dir)
    return out


def main():
    ap = argparse.ArgumentParser(description="Emit note->session mapping JSON.")
    ap.add_argument("--dataset", required=True, help="LongMemEval dataset JSON")
    ap.add_argument("--preextracted-dir", required=True,
                    help="Note tree, e.g. data/longmemeval/longmemeval_s_cleaned/tag_graph/openai/gpt-oss")
    ap.add_argument("--output", required=True, help="Mapping JSON output path")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    cases = load_dataset(Path(args.dataset))
    if args.limit:
        cases = cases[:args.limit]
    mapping = build_mapping(cases, Path(args.preextracted_dir))

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(mapping, ensure_ascii=False), encoding="utf-8")
    n_notes = sum(len(v) for v in mapping.values())
    print(f"Wrote mapping for {len(mapping)} cases, {n_notes} notes -> {out_path}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd /Users/ambery/mem_retrieval && python3 -m unittest references.evaluations.test_emit_note_session_map -v`
Expected: PASS (1 test).

- [ ] **Step 5: Smoke the CLI on 3 real cases**

Run:
```bash
cd /Users/ambery/mem_retrieval && python3 references/evaluations/emit_note_session_map.py \
  --dataset benchmark/longmemeval/longmemeval_s_cleaned.json \
  --preextracted-dir data/longmemeval/longmemeval_s_cleaned/tag_graph/openai/gpt-oss \
  --output eval/results/openclaw_notes/map_s_cleaned_gpt-oss.json --limit 3
```
Expected: prints `Wrote mapping for 3 cases, <N> notes`; the JSON has 3 question_ids, each a non-empty `{note.md: session_id}` dict, no `ontology.md` key.

- [ ] **Step 6: Commit** *(references/ is gitignored; commit the doc/runbook trace only if tracked. Record completion in the plan checkbox.)*

```bash
cd /Users/ambery/mem_retrieval && git add -f references/evaluations/emit_note_session_map.py references/evaluations/test_emit_note_session_map.py && git commit -m "feat(eval): note->session mapping emitter for openclaw notes bench"
```

---

## Task 2: U2a — pure TS scoring module

**Files:**
- Create: `~/openclaw-memory-bench/openclaw-src/bench/notes-scoring.ts`
- Test: `~/openclaw-memory-bench/openclaw-src/bench/notes-scoring.test.ts`

**Interfaces:**
- Produces:
  - `hitsToSessions(hitPaths: string[], map: Record<string,string>): string[]` — basename each path, map note→session, dedup preserving order.
  - `recallAtK(retrieved: string[], gold: string[], k: number): number` — `|distinct(retrieved[:k]) ∩ gold| / |gold|`.
  - `mrr(retrieved: string[], gold: string[]): number` — reciprocal rank of first gold.
- Consumed by: Task 3 (`longmemeval-notes.ts`).

- [ ] **Step 1: Write the failing test**

```typescript
// bench/notes-scoring.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { hitsToSessions, recallAtK, mrr } from "./notes-scoring.ts";

test("hitsToSessions maps basenames and dedups in order", () => {
  const map = { "a.md": "S1", "b.md": "S1", "c.md": "S2" };
  const sessions = hitsToSessions(["/x/a.md", "/x/b.md", "/x/c.md"], map);
  assert.deepEqual(sessions, ["S1", "S2"]);
});

test("hitsToSessions skips unmapped notes", () => {
  const map = { "a.md": "S1" };
  assert.deepEqual(hitsToSessions(["/x/a.md", "/x/ghost.md"], map), ["S1"]);
});

test("recallAtK is |topk ∩ gold| / |gold|", () => {
  // gold has 2 sessions, top-2 retrieves 1 of them -> 0.5
  assert.equal(recallAtK(["S1", "S9"], ["S1", "S2"], 2), 0.5);
  assert.equal(recallAtK(["S1", "S2"], ["S1", "S2"], 2), 1);
  assert.equal(recallAtK(["S9"], ["S1"], 1), 0);
});

test("mrr returns reciprocal rank of first gold", () => {
  assert.equal(mrr(["S9", "S1"], ["S1"]), 0.5);
  assert.equal(mrr(["S9"], ["S1"]), 0);
});
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd ~/openclaw-memory-bench/openclaw-src && pnpm exec tsx bench/notes-scoring.test.ts`
Expected: FAIL — cannot find module `./notes-scoring.ts`.

- [ ] **Step 3: Write minimal implementation**

```typescript
// bench/notes-scoring.ts
// Pure scoring helpers for the notes-corpus bench. Metric matches
// references/evaluations/metrics.py exactly (session-level recall, not hit@k).

export function hitsToSessions(hitPaths: string[], map: Record<string, string>): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const p of hitPaths) {
    const fname = p.split("/").pop() ?? p;
    const sid = map[fname];
    if (sid && !seen.has(sid)) {
      seen.add(sid);
      out.push(sid);
    }
  }
  return out;
}

export function recallAtK(retrieved: string[], gold: string[], k: number): number {
  const goldSet = new Set(gold);
  if (goldSet.size === 0) return 0;
  const topk = new Set(retrieved.slice(0, k));
  let hit = 0;
  for (const s of topk) if (goldSet.has(s)) hit++;
  return hit / goldSet.size;
}

export function mrr(retrieved: string[], gold: string[]): number {
  const goldSet = new Set(gold);
  for (let i = 0; i < retrieved.length; i++) {
    if (goldSet.has(retrieved[i]!)) return 1 / (i + 1);
  }
  return 0;
}
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd ~/openclaw-memory-bench/openclaw-src && pnpm exec tsx bench/notes-scoring.test.ts`
Expected: PASS — `# pass 4`.

- [ ] **Step 5: Commit**

```bash
cd ~/openclaw-memory-bench/openclaw-src && git add bench/notes-scoring.ts bench/notes-scoring.test.ts && git commit -m "feat(bench): pure note->session scoring (offline_eval-matching recall)"
```

---

## Task 3: U2b — `longmemeval-notes.ts` bench harness

**Files:**
- Create: `~/openclaw-memory-bench/openclaw-src/bench/longmemeval-notes.ts` (start as a copy of `bench/longmemeval.ts`)
- Consumes: `notes-scoring.ts` (Task 2), U1 mapping JSON (Task 1), the note tree under `data/.../tag_graph/openai/<model>`.
- Produces: `report.json` with per-instance `recall_at_1/5/10`, `mrr`, aggregated as **mean** overall + per question_type.

- [ ] **Step 1: Copy the source bench as the starting point**

Run: `cd ~/openclaw-memory-bench/openclaw-src && cp bench/longmemeval.ts bench/longmemeval-notes.ts`

- [ ] **Step 2: Add notes env knobs + import the scorer**

In `bench/longmemeval-notes.ts`, after the existing `reportPath` env line, add:

```typescript
const notesRoot =
  process.env.BENCH_NOTES_ROOT ??
  "/Users/ambery/mem_retrieval/data/longmemeval/longmemeval_s_cleaned/tag_graph/openai/gpt-oss";
const mappingPath =
  process.env.BENCH_MAPPING ??
  "/Users/ambery/mem_retrieval/eval/results/openclaw_notes/map_s_cleaned_gpt-oss.json";
const retrievalDepth = Number(process.env.BENCH_DEPTH ?? 40);
```

At the top with the other imports add:

```typescript
import { hitsToSessions, recallAtK, mrr as mrrScore } from "./notes-scoring.ts";
```

After the dataset is read (`const all = JSON.parse(...)`), load the mapping:

```typescript
const noteSessionMap = JSON.parse(await fsp.readFile(mappingPath, "utf8")) as Record<
  string,
  Record<string, string>
>;
```

- [ ] **Step 3: Replace the write step (5b) — ingest notes, not raw sessions**

Replace the `// 5b. Write each haystack session` block (the `await Promise.all(inst.haystack_session_ids.map(...))`) **and** delete the distractor block (`// 5b-extra ...`) with:

```typescript
  // 5b. Copy this case's pre-extracted notes into memoryDir (exclude ontology.md)
  const caseNotesDir = path.join(notesRoot, inst.question_id);
  let copiedNotes = 0;
  try {
    const entries = await fsp.readdir(caseNotesDir);
    await Promise.all(
      entries
        .filter((f) => f.endsWith(".md") && f !== "ontology.md")
        .map(async (f) => {
          await fsp.copyFile(path.join(caseNotesDir, f), path.join(memoryDir, f));
          copiedNotes++;
        }),
    );
  } catch (err) {
    console.error(`${tag} no notes dir ${caseNotesDir}:`, err);
    continue;
  }
```

- [ ] **Step 4: Replace the search/rank step (5d–5e) — depth 40, score via U2a**

Replace the search call's `maxResults: topK` with `maxResults: retrievalDepth`, then replace the `// 5e. Find best rank ...` block with:

```typescript
  // 5e. Map note hits -> sessions, dedup, score with offline_eval metric
  const hitPaths = hits.map((h) => h.path);
  const caseMap = noteSessionMap[inst.question_id] ?? {};
  const rankedSessions = hitsToSessions(hitPaths, caseMap);
  const gold = inst.answer_session_ids;
  const r1 = recallAtK(rankedSessions, gold, 1);
  const r5 = recallAtK(rankedSessions, gold, 5);
  const r10 = recallAtK(rankedSessions, gold, 10);
  const rr = mrrScore(rankedSessions, gold);
  const goldSet = new Set(gold);
  let bestRank: number | null = null;
  for (let h = 0; h < rankedSessions.length; h++) {
    if (goldSet.has(rankedSessions[h]!)) { bestRank = h + 1; break; }
  }
  const hitsTop10 = rankedSessions.slice(0, 10).map((sid) => ({ sessionId: sid, score: 0 }));
```

Then in the `results.push({...})` object, add the four scores:

```typescript
    recall_at_1: r1,
    recall_at_5: r5,
    recall_at_10: r10,
    mrr: rr,
```

And extend the `InstanceResult` type (near the top) with:

```typescript
  recall_at_1: number;
  recall_at_5: number;
  recall_at_10: number;
  mrr: number;
```

- [ ] **Step 5: Replace `summarize()` to average per-instance recall (mean, not hit@k)**

Replace the body of `function summarize(rows, label)` after the `if (rows.length === 0)` guard with:

```typescript
  const mean = (f: (r: (typeof rows)[number]) => number) =>
    rows.reduce((a, r) => a + f(r), 0) / rows.length;
  const searchMs = rows.map((r) => r.searchMs);
  return {
    label,
    n: rows.length,
    "recall@1": +(mean((r) => r.recall_at_1) * 100).toFixed(1),
    "recall@5": +(mean((r) => r.recall_at_5) * 100).toFixed(1),
    "recall@10": +(mean((r) => r.recall_at_10) * 100).toFixed(1),
    MRR: +mean((r) => r.mrr).toFixed(3),
    misses: rows.filter((r) => r.recall_at_5 === 0).length,
    ingest_mean_ms: +(mean((r) => r.ingestMs)).toFixed(0),
    search_p50_ms: +pct(searchMs, 50).toFixed(1),
    search_p95_ms: +pct(searchMs, 95).toFixed(1),
    search_p99_ms: +pct(searchMs, 99).toFixed(1),
  };
```

- [ ] **Step 6: Smoke run on 2 cases (requires LM Studio running with nomic loaded)**

First ensure the mapping exists for these 2 cases:
```bash
cd /Users/ambery/mem_retrieval && python3 references/evaluations/emit_note_session_map.py \
  --dataset benchmark/longmemeval/longmemeval_s_cleaned.json \
  --preextracted-dir data/longmemeval/longmemeval_s_cleaned/tag_graph/openai/gpt-oss \
  --output eval/results/openclaw_notes/map_s_cleaned_gpt-oss.json --limit 2
```
Then:
```bash
cd ~/openclaw-memory-bench/openclaw-src && \
BENCH_LIMIT=2 BENCH_DEPTH=40 \
BENCH_DATASET=/Users/ambery/mem_retrieval/benchmark/longmemeval/longmemeval_s_cleaned.json \
BENCH_NOTES_ROOT=/Users/ambery/mem_retrieval/data/longmemeval/longmemeval_s_cleaned/tag_graph/openai/gpt-oss \
BENCH_MAPPING=/Users/ambery/mem_retrieval/eval/results/openclaw_notes/map_s_cleaned_gpt-oss.json \
BENCH_REPORT=/Users/ambery/mem_retrieval/eval/results/openclaw_notes/report_s_cleaned_gpt-oss_n2.json \
pnpm exec tsx bench/longmemeval-notes.ts
```
Expected: per-case lines print `ingest=...ms search=...ms`; an `=== overall ===` table with `recall@1/5/10` columns; `report_*_n2.json` written with `overall.recall@5` a number in `[0,100]` and `perInstance[0].recall_at_5` present. (If every case shows 0 hits, confirm LM Studio is serving `text-embedding-nomic-embed-text-v1.5`.)

- [ ] **Step 7: Commit**

```bash
cd ~/openclaw-memory-bench/openclaw-src && git add bench/longmemeval-notes.ts && git commit -m "feat(bench): longmemeval-notes harness (ingest TagGraph notes, offline_eval-matching recall)"
```

---

## Task 4: U3 — openclaw vs TagGraph comparison table

**Files:**
- Create: `references/evaluations/compare_openclaw_taggraph.py`
- Test: `references/evaluations/test_compare_openclaw_taggraph.py`

**Interfaces:**
- Consumes: openclaw `report.json` (`{overall, perType:[{label,n,"recall@1","recall@5","recall@10",MRR}], perInstance}`); TagGraph `offline_eval_<model>.csv` (columns incl. `question_type`, `recall_at_1`, `recall_at_5`, `mrr`).
- Produces: `summarize_taggraph_csv(path) -> {"overall": {...}, "perType": {qtype: {...}}}` with mean `recall@1/5`, MRR; `build_table(openclaw_report, taggraph_csv) -> str` (markdown).

- [ ] **Step 1: Write the failing test**

```python
# references/evaluations/test_compare_openclaw_taggraph.py
import sys, csv, json, tempfile, unittest
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from compare_openclaw_taggraph import summarize_taggraph_csv, build_table


class CompareTest(unittest.TestCase):
    def test_summarize_csv_means_per_type(self):
        p = Path(tempfile.mkdtemp()) / "tg.csv"
        with p.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["question_type", "recall_at_1", "recall_at_5", "mrr"])
            w.writeheader()
            w.writerow({"question_type": "multi-session", "recall_at_1": "1.0", "recall_at_5": "1.0", "mrr": "1.0"})
            w.writerow({"question_type": "multi-session", "recall_at_1": "0.0", "recall_at_5": "0.0", "mrr": "0.0"})
        s = summarize_taggraph_csv(p)
        self.assertAlmostEqual(s["overall"]["recall@5"], 0.5)
        self.assertAlmostEqual(s["perType"]["multi-session"]["recall@1"], 0.5)

    def test_build_table_contains_both_engines(self):
        report = {"overall": {"recall@1": 84.2, "recall@5": 93.6, "MRR": 0.88},
                  "perType": [{"label": "multi-session", "recall@1": 82.7, "recall@5": 96.2, "MRR": 0.879}]}
        tg = {"overall": {"recall@1": 0.12, "recall@5": 0.36, "MRR": 0.30},
              "perType": {"multi-session": {"recall@1": 0.1, "recall@5": 0.3, "MRR": 0.25}}}
        table = build_table(report, tg)
        self.assertIn("openclaw", table)
        self.assertIn("TagGraph", table)
        self.assertIn("multi-session", table)


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /Users/ambery/mem_retrieval && python3 -m unittest references.evaluations.test_compare_openclaw_taggraph -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'compare_openclaw_taggraph'`.

- [ ] **Step 3: Write minimal implementation**

```python
# references/evaluations/compare_openclaw_taggraph.py
"""Fold an openclaw notes-bench report.json and a TagGraph offline_eval CSV
into one markdown comparison table (overall + per question_type).

openclaw report stores recall as percentages (0-100); TagGraph CSV stores
per-row recall as fractions (0-1). We normalize both to fractions internally
and render percentages.
"""
import sys
import csv
import json
import argparse
from pathlib import Path
from typing import Dict


def summarize_taggraph_csv(path: Path) -> Dict[str, Dict[str, Dict[str, float]]]:
    rows = list(csv.DictReader(Path(path).open(encoding="utf-8")))
    def agg(subset):
        n = len(subset)
        if n == 0:
            return {"recall@1": 0.0, "recall@5": 0.0, "MRR": 0.0}
        return {
            "recall@1": sum(float(r["recall_at_1"]) for r in subset) / n,
            "recall@5": sum(float(r["recall_at_5"]) for r in subset) / n,
            "MRR": sum(float(r["mrr"]) for r in subset) / n,
        }
    per_type: Dict[str, list] = {}
    for r in rows:
        per_type.setdefault(r["question_type"], []).append(r)
    return {
        "overall": agg(rows),
        "perType": {qt: agg(sub) for qt, sub in per_type.items()},
    }


def _oc(d: Dict, key: str) -> float:
    # openclaw stores 0-100 percentages for recall, raw MRR
    v = float(d.get(key, 0.0))
    return v / 100.0 if key.startswith("recall@") else v


def build_table(openclaw_report: Dict, taggraph: Dict) -> str:
    oc_overall = openclaw_report["overall"]
    oc_by_type = {row["label"]: row for row in openclaw_report.get("perType", [])}
    lines = [
        "| question_type | engine | recall@1 | recall@5 | MRR |",
        "|---|---|---|---|---|",
    ]

    def row(label: str, oc: Dict, tg: Dict):
        lines.append(
            f"| {label} | openclaw | {_oc(oc,'recall@1')*100:.1f} | "
            f"{_oc(oc,'recall@5')*100:.1f} | {_oc(oc,'MRR'):.3f} |"
        )
        lines.append(
            f"| {label} | TagGraph | {tg['recall@1']*100:.1f} | "
            f"{tg['recall@5']*100:.1f} | {tg['MRR']:.3f} |"
        )

    row("overall", oc_overall, taggraph["overall"])
    for qt in sorted(set(oc_by_type) | set(taggraph["perType"])):
        oc = oc_by_type.get(qt, {})
        tg = taggraph["perType"].get(qt, {"recall@1": 0.0, "recall@5": 0.0, "MRR": 0.0})
        row(qt, oc, tg)
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--openclaw-report", required=True)
    ap.add_argument("--taggraph-csv", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    report = json.loads(Path(args.openclaw_report).read_text(encoding="utf-8"))
    tg = summarize_taggraph_csv(Path(args.taggraph_csv))
    table = build_table(report, tg)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(table + "\n", encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd /Users/ambery/mem_retrieval && python3 -m unittest references.evaluations.test_compare_openclaw_taggraph -v`
Expected: PASS (2 tests).

- [ ] **Step 5: Commit**

```bash
cd /Users/ambery/mem_retrieval && git add -f references/evaluations/compare_openclaw_taggraph.py references/evaluations/test_compare_openclaw_taggraph.py && git commit -m "feat(eval): openclaw vs TagGraph comparison table builder"
```

---

## Task 5: First full run (gpt-oss) + write-up

**Files:**
- Output: `eval/results/openclaw_notes/report_s_cleaned_gpt-oss_n500.json`, comparison `.md`
- Create: `wiki/longmemeval-openclaw-vs-taggraph-same-notes.md`
- Modify: `wiki/Home.md` (add index line)

**Interfaces:** Consumes Tasks 1–4. No new code; this is the runbook that produces the headline result.

- [ ] **Step 1: Ensure a TagGraph baseline CSV exists for gpt-oss**

Confirm `references/evaluations/results/offline_eval_gpt-oss.csv` (or `offline_eval_depth40_gpt-oss.csv`) exists and has `recall_at_5` populated. If stale/missing, regenerate:
```bash
cd /Users/ambery/mem_retrieval && python3 references/evaluations/offline_eval.py \
  --dataset benchmark/longmemeval/longmemeval_s_cleaned.json \
  --preextracted-dir data/longmemeval/longmemeval_s_cleaned/tag_graph/openai/gpt-oss \
  --retrieval-depth 40 --llm dummy --output references/evaluations/results/offline_eval_depth40_gpt-oss.csv
```
Expected: CSV with 500 rows.

- [ ] **Step 2: Emit the full mapping (500 cases)**

```bash
cd /Users/ambery/mem_retrieval && python3 references/evaluations/emit_note_session_map.py \
  --dataset benchmark/longmemeval/longmemeval_s_cleaned.json \
  --preextracted-dir data/longmemeval/longmemeval_s_cleaned/tag_graph/openai/gpt-oss \
  --output eval/results/openclaw_notes/map_s_cleaned_gpt-oss.json
```
Expected: `Wrote mapping for 500 cases, ~109000 notes`.

- [ ] **Step 3: Run the openclaw notes bench, full 500 (LM Studio must be up)**

```bash
cd ~/openclaw-memory-bench/openclaw-src && \
BENCH_LIMIT=500 BENCH_DEPTH=40 \
BENCH_DATASET=/Users/ambery/mem_retrieval/benchmark/longmemeval/longmemeval_s_cleaned.json \
BENCH_NOTES_ROOT=/Users/ambery/mem_retrieval/data/longmemeval/longmemeval_s_cleaned/tag_graph/openai/gpt-oss \
BENCH_MAPPING=/Users/ambery/mem_retrieval/eval/results/openclaw_notes/map_s_cleaned_gpt-oss.json \
BENCH_REPORT=/Users/ambery/mem_retrieval/eval/results/openclaw_notes/report_s_cleaned_gpt-oss_n500.json \
pnpm exec tsx bench/longmemeval-notes.ts | tee /Users/ambery/mem_retrieval/eval/results/openclaw_notes/run_s_cleaned_gpt-oss_n500.log
```
Expected: completes 500/500; `=== overall ===` prints recall@1/5/10; report json written. (Per spec §2 cost estimate, ~2–3 h embedding via remote, faster if cached.)

- [ ] **Step 4: Build the comparison table**

```bash
cd /Users/ambery/mem_retrieval && python3 references/evaluations/compare_openclaw_taggraph.py \
  --openclaw-report eval/results/openclaw_notes/report_s_cleaned_gpt-oss_n500.json \
  --taggraph-csv references/evaluations/results/offline_eval_depth40_gpt-oss.csv \
  --output eval/results/openclaw_notes/compare_s_cleaned_gpt-oss.md
```
Expected: prints a markdown table with `overall` + per-type rows, both engines.

- [ ] **Step 5: Write the wiki page**

Create `wiki/longmemeval-openclaw-vs-taggraph-same-notes.md` following the wiki convention (dataset, pipeline entrypoint, output path, date up top). Paste the comparison table; state which hypothesis (H1 extraction-bound / H2 algorithm-bound from spec §1) the numbers support, with the per-type read. Add an index line to `wiki/Home.md`.

- [ ] **Step 6: Verify the claim before writing conclusions**

Re-read `eval/results/openclaw_notes/run_*.log`: confirm 500 evaluated, 0 "no notes dir" / "no manager" skips. Confirm the openclaw overall recall@5 in the table matches `report.overall["recall@5"]`. Only then state the finding. (Per superpowers:verification-before-completion — evidence before assertions.)

- [ ] **Step 7: Commit the write-up**

```bash
cd /Users/ambery/mem_retrieval && git add wiki/longmemeval-openclaw-vs-taggraph-same-notes.md wiki/Home.md && git commit -m "docs(wiki): openclaw vs TagGraph on identical notes (s_cleaned, gpt-oss, N=500)"
```

---

## Self-Review

- **Spec coverage:** U1 (§4 mapping) → Task 1; U2 notes bench (§4) → Tasks 2–3; U3 comparison (§4) → Task 4; fairness controls §6 (identical corpus, recall definition, depth 40, isolation) → Global Constraints + Tasks 2/3; scope §2 (gpt-oss primary, session-level recall, nomic) → Task 5. Out-of-scope items (§7.1 baselines, §8/title Neo4j, LLM-judge) explicitly deferred. **No gaps for the openclaw part.**
- **Placeholder scan:** every code step has complete code; run commands have exact paths + expected output. None found.
- **Type consistency:** `hitsToSessions/recallAtK/mrr` signatures identical across Task 2 (def), Task 3 (use). `summarize_taggraph_csv` returns `{overall, perType}` consumed by `build_table` in Task 4. openclaw report keys (`recall@1/5/10`, `MRR`, `perType[].label`) match Task 3's `summarize()` output and Task 4's parser.
