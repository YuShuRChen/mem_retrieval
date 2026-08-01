# LongMemEval — qwen3-small (s_cleaned) quality + qwen3-big (oracle) failure

**Pipeline:** `src/evaluations/longmemeval_to_taggraph.py` (NRP / Nautilus, `openai` provider)
**Date:** 2026-06-15

Two runs assessed:

| Run | Path | Verdict |
|---|---|---|
| qwen3-small / s_cleaned | `data/longmemeval/longmemeval_s_cleaned/tag_graph/openai/qwen3-small/` | ✅ Good, usable |
| qwen3 (big) / oracle | `data/longmemeval/longmemeval_oracle/tag_graph/openai/qwen3/` | ❌ Total failure (all empty) |

---

## 1. qwen3-small / s_cleaned — good, usable

Complete: **250 cases, every case has memories, 57,362 memories, 0 malformed headers.**

Compared with the gpt-oss baseline on the same dataset (60-case sample each):

| Metric | **qwen3-small** | gpt-oss |
|---|---|---|
| Memories / case | 221 | 250 |
| `who` | 97% | 89% |
| `when` | **32%** | 18% |
| `where` | **34%** | 21% |
| `why` (filled) | **79%** | 35% |
| `emotion` | 0% | 0% |
| `#tags` / memory | 11.6 | 9.8 |

**Findings (spot-checked, not assumed):**
- **Higher 5W recall than gpt-oss** (when/where/why ~1.5–2×) — good for retrieval.
- **Heavy `topic/*` (19,651 tags) is *real subjects*, not noise**: `topic/sustainability`,
  `topic/mental_health`, `topic/book_recommendations`, `topic/climate_change`. s_cleaned is
  topical Q&A, so aggressive subject indexing is an asset here. (Different from the ATANT run,
  where qwen3 produced `topic/*_inquiry` meta-noise.)
- `why` tags are genuine goals/reasons (`goal/learning`, `goal/trip_planning`,
  `reason/cost_saving`) but lean **generic/formulaic** — moderate information value.
- Minor: ~126 empty `topic/` (malformed); emotion 0% (dataset has little affect).

**Verdict:** solid; 5W more complete than gpt-oss. Suitable as a primary run.
Post-process to drop empty `topic/`.

---

## 2. qwen3 (big) / oracle — total failure (empty)

470 case dirs, **all `ontology.md` empty (0 lines), 0 memories, 0 batch-json cache.**

### Root cause (empirically verified against NRP, not inferred from comments)

oracle ran `qwen3` with the ingest defaults `json_mode + enable_thinking=False`. Live test:

| Settings tried | Result |
|---|---|
| **json + `enable_thinking=False`** (exact ingest setting) | ❌ **HTTP 500 InternalServerError every call** |
| json + no flag, max_tokens=512 | `finish=length`, **content length 0** (budget burned on reasoning) |
| json + no flag, max_tokens=4096 | ❌ **timeout** (>120 s) |
| no-json + max_tokens=4096 | ❌ **timeout** |

Chain: `qwen3` + `enable_thinking=False` → **500 on every batch** → tenacity retries 3× and
still fails → no batch in a case ever succeeds → pipeline writes an empty `ontology.md` and moves
on → all 470 cases empty. (No cache written because cache is only written on success.)

### Why qwen3-big's reasoning is a liability *for this workload*

Reasoning isn't bad in general — it's a **mismatch** for our task × scale:

1. **The task needs no reasoning.** We do structured extraction (turn → 5W JSON). The answer is
   in the text; chain-of-thought adds nothing to quality.
2. **Reasoning shares the `max_tokens` budget → this is what produces *empty* output.**
   `max_tokens` caps total output (thinking + answer). A reasoning model spends the budget on
   hidden thinking first, then emits the answer. Too small → it hits the cap mid-thought
   (`finish_reason=length`) and emits **zero** JSON. Too large → it thinks so long it **times out**.
   So it's not "a bit slower" — it's 500 / empty / timeout, i.e. no usable output.
3. **Scale multiplies the cost.** s_cleaned alone is ~57k batches; oracle is hundreds of batches
   per case. Every batch pays the reasoning tax (often 10–50× the answer tokens) for zero quality
   gain, and wall-clock becomes impractical (qwen3-small finishes fast; qwen3-big would take days
   and stall).

"Can't turn it off" is specific to this NRP deployment: the disable flag 500s, and without it the
model always reasons. **qwen3-small accepts `enable_thinking=False` (no 500) and is fast** — which
is why its s_cleaned run is complete and good.

### Recommendation

Don't try to rescue qwen3-big with bigger token/timeout limits. **Re-run oracle with qwen3-small**
(fast, stable, quality verified). The 470 empty case dirs are treated as cache hits, so delete them
or pass `--no-cache` first.

If qwen3-big must be used later, the code would need: special-case `model == "qwen3"` →
`enable_thinking=None` **and** a very large `max_tokens` **and** a long per-request timeout **and**
reasoning-aware JSON parsing — and it would still be slow. Not worth it for extraction.
