# LongMemEval — Retrieval-only: graph_memory vs baselines

**Dataset:** `data/longmemeval_s_cleaned.json` (first 20 cases)
**Pipeline:** `src/evaluations/run_experiment.py --system <sys> --no-answer` (new retrieval-only mode)
**Extraction LLM (graph_memory only):** LM Studio `meta-llama-3.1-8b-instruct`, context 16384
**Output root:** `eval/results/ro_*.csv` + `.summary.json`
**Date:** 2026-06-16

First end-to-end **retrieval** measurement of the in-repo `graph_memory`
(`src/evaluations/graph_memory/`, 5W tags + ontology graph walk) against the
no-memory / full-history baselines. The answer-generation LLM step is skipped
(`--no-answer`), so only retrieval metrics are meaningful — `answer_f1/em` are 0
by construction.

> ⚠️ **Preliminary.** 20-case pilot only, all of question_type
> `single-session-user`. Not the full dataset, no QA metrics, `openclaw_ts` not
> yet run. Numbers below are directional, not a final benchmark.

---

## 1. Results (20 cases, k=10)

| Metric | **graph_memory** | no_memory | full_history |
|---|---|---|---|
| recall@1 | **0.350** | 0.000 | 0.000 |
| recall@3 | **0.350** | 0.000 | 0.000 |
| recall@5 | **0.450** | 0.000 | 0.050 |
| precision@5 | **0.237** | 0.000 | 0.010 |
| mrr | **0.380** | 0.000 | 0.052 |

**graph_memory cost:** ~22.5 s/extraction × ~49 sessions/case, ≈137k tokens/case
(local 8B; full 20-case run ≈ 6 h).

### How to read it
- **graph_memory clearly beats both baselines** — recall@5 0.45 vs full_history
  0.05 vs no_memory 0. The tag-graph walk does rank the correct session highly
  (mrr 0.38 ⇒ the gold session usually lands in the top 2–3 when found).
- **no_memory / full_history ≈ floor.** They are not retrieval rankers:
  `no_memory` retrieves nothing; `full_history` returns all sessions in original
  (chronological) order, so recall@k only sees the first k by position. Their
  real role is to feed the answer LLM — which is skipped here.

---

## 2. Per-case breakdown (graph_memory)

- **Hit (recall@5 > 0): 9 / 20.  Missed entirely: 11 / 20.**
- Outcomes are bimodal — cases are mostly 1.0 or 0.0, i.e. "key entity got
  tagged → hit; not tagged → total miss."
- All 20 cases are `single-session-user`, so no cross-type signal yet.

Sanity (n=2, same config): recall@1/3/5 = 0.50 (1 hit `118b2229`, 1 miss
`e47becba`), 0 extraction errors after raising context to 16384.

**Missed cases (dataset position):** 0 `e47becba`, 2 `51a45a95`, 3 `58bf7951`,
4 `1e043500`, 7 `6f9b354f`, 10 `5d3d2817`, 12 `c960da58`, 13 `3b6f954b`,
14 `726462e0`, 16 `66f24dbb`, 17 `ad7109d1`.

---

## 3. Notes / gotchas

- **Context size matters.** A first attempt with the model loaded at
  `n_ctx=4096` failed every `extract_5w` call (`n_keep >= n_ctx`) → recall 0.
  Reloading at 16384 fixed it. Extraction prompt = session text + growing
  ontology, which exceeds 4k quickly.
- **This is not the pre-extracted `.md` corpus.** `run_experiment` uses
  `src/evaluations/graph_memory/` (slash-format `#cat/Value`), which **re-extracts
  per case** — it does *not* read the `TagGraph` (`src/methods/tag_graph/`,
  colon-format `#cat:value`) corpus under `data/longmemeval/.../tag_graph/`.
- `--no-answer` retrieval-only mode added to `runner.py` (guards every
  `llm.answer` call) + `run_experiment.py` (`--no-answer` flag).

---

## 4. Next

- **Diagnose the 11 misses** with `--trace-dir eval/results/trace_gm` (running):
  inspect extracted 5W of the gold session vs the query's matched tags. Working
  hypothesis: misses are dominated by key entities never being tagged →
  extraction-quality bottleneck.
- **`openclaw_ts`** (real TS engine) via `bench/longmemeval.ts` in
  `~/openclaw-memory-bench/openclaw-src/` — needs an embedding model loaded in
  LM Studio. Fill its recall@1/5 into the table for a 4-way comparison.
- Scale beyond 20 cases and cover other question_types (`--offset`).
