# A-MEM baseline on LongMemEval-S and ATANT — design

Date: 2026-08-04
Status: approved, pending implementation plan

## Purpose

Run `src/methods/A-mem-sys` (vendored, currently unintegrated) as a retrieval
baseline on LongMemEval-S and ATANT, reusing the existing 5W-note extraction
data (gpt-oss / gemma / qwen3-small) already produced for the accepted COLM
paper. This is a new follow-up analysis for a future paper. It does not
modify the accepted paper's scope, camera-ready numbers, or the "pure graph
methods only, no dense/openclaw" decision recorded in `CLAUDE.md`
(2026-07-01).

## Corpus

Four-pass hierarchical 5W notes only — not `legacy_2026-06_unversioned`
(near-turn-level, ~250 notes/case, would cost ~700k A-MEM-internal LLM calls
and is not the extraction method the paper describes). Per-model case counts
are taken as-is from whatever is currently the most complete four-pass
extraction; no backfilling before this run.

| dataset | model | cases | notes |
|---|---|---|---|
| LongMemEval-S | gpt-oss (v1) | 433 | 4,822 |
| LongMemEval-S | gemma (most-complete v2, hash `66ce8553`) | 86 | 8,431 |
| LongMemEval-S | qwen3-small (v2, hash `66ce8553`) | 134 | 8,621 |
| ATANT core | gpt-oss / gemma / qwen3-small | 50 each | 444 each |

Total: ~23,200 notes, 803 cases. LongMemEval-S per-model N differs (433 /
86 / 134) — report per-model numbers, do not present them as a controlled
cross-model comparison at equal N. ATANT core is matched (50 stories, all
three models) and can be compared directly. ATANT stress rounds 2–5 are out
of scope for this round.

## Evaluation scope

Retrieval-only: recall@1/3/5 + MRR, same scorer and CSV schema as
`tag_graph` / `adaptive_graph`. No answer-generation LLM call, no QA
scoring — matches the project's existing retrieval-only convention.

## A-MEM's internal LLM

A-MEM is not a passive retriever: `AgenticMemorySystem.add_note()` fires two
LLM calls per note beyond the first in a case — `analyze_content` (keywords /
context / tags) and an evolution decision against its 5 nearest neighbors
(`memory_system.py:163`, `:625`). This is separate from which model produced
the input notes, and must be held constant across all three note corpora so
the comparison isolates the extraction-model effect.

Model: **`gpt-4o-mini` via the real OpenAI API**, using A-MEM's own native
`OpenAIController` (`llm_controller.py:45`) as-is — no custom base_url
routing needed, since this is already A-MEM's built-in default and hits
`api.openai.com` directly, not NRP. Embedding model stays A-MEM's default
`all-MiniLM-L6-v2` (local, free).

Reliability note: `OpenAIController.get_completion` has no retry logic. Wrap
each `add_note()` call (or the underlying `get_completion`) with bounded
retry/backoff for transient OpenAI errors — reuse `src/llm/retry.py`
classification helpers where the call shape fits.

## Architecture

Two pieces, kept separate on purpose:

1. **`AmemRetriever`** (`src/evaluations/evaluation/retrievers/amem.py`) —
   conforms to the existing `NoteRetriever` protocol
   (`evaluation/protocols.py`), registered in
   `evaluation/retriever_factory.py` (`supported` tuple + branch) and in
   `evaluate_benchmark.py`'s `--method` choices as `amem`. Constructed once
   per `case_dir`: globs `*.md` notes in filename order (preserves the
   date/session/turn ordering baked into filenames, which matters because
   evolution decisions depend on insertion order), feeds each into a fresh
   `AgenticMemorySystem(llm_backend="openai", llm_model="gpt-4o-mini")`,
   and keeps a `note_id -> filename` map. `.search(query, depth)` calls the
   system's retrieval and returns `RawRetrievedItem`s with `filename` mapped
   back so the existing session-mapping/scoring code needs no changes. This
   makes `amem` usable through the standard CLI for single-case checks and
   the ATANT pilot.
2. **Standalone parallel runner** (new script, not yet placed — proposed
   `src/evaluations/run_amem_parallel.py`) — `evaluate_benchmark.py` runs
   cases in a plain sequential `for case in valid_cases:` loop
   (`evaluate_benchmark.py:161,217`) with no worker concept; that loop is
   shared by every method (`tag_graph`, `adaptive_graph`), so it is not
   touched. The parallel runner instead drives `AmemRetriever` +
   scoring directly across a thread pool keyed by case (cases are
   independent; notes within one case must stay sequential because
   evolution depends on prior insertion order — same constraint
   `ingest_benchmark.py --workers` already works around at the case level).
   Output CSV uses the same schema as `evaluate_benchmark.py` so results
   are directly comparable and mergeable.

Vendored import: `src/methods/A-mem-sys/` is hyphenated and not a valid
Python package path — import via `importlib.util.spec_from_file_location`
in the adapter, not by renaming the vendored directory.

## Error handling / resume

No new checkpoint machinery. If a run is interrupted, split the remaining
work with `evaluate_benchmark.py`'s existing `--start-index`/`--end-index`
(or the parallel runner's equivalent case-range option) and concatenate
result CSVs afterward — `evaluate_benchmark.py` has no built-in resume
either, so this matches existing practice rather than adding a new pattern
just for `amem`.

## Cost and time estimate

~45,600 A-MEM-internal `gpt-4o-mini` calls (23,206 `analyze_content` + 22,403
evolution calls, one skipped per case for the first note added).

Estimated token use (blended, based on observed note length and A-MEM's
prompt templates — evolution prompts are larger because they embed up to 5
neighbor notes plus the evolution instructions):

| call type | count | est. input tok | est. output tok |
|---|---|---|---|
| `analyze_content` | 23,206 | ~350 | ~150 |
| evolution | 22,403 | ~1,550 | ~350 |
| **total** | | **~42.8M** | **~11.3M** |

At `gpt-4o-mini` pricing ($0.15 / 1M input, $0.60 / 1M output — verify
current pricing before committing budget):

**Estimated cost: ~$13, plausible range ~$10–25** given the estimate is
built from a single sample note and A-MEM's prompt templates, not measured
usage.

Time: real OpenAI API, not NRP, so no observed-throttling risk at this call
volume. With the parallel runner at 10–20 concurrent case-workers, **~1.5–4
hours** wall clock (vs. ~25–26 hours if run through the existing sequential
`evaluate_benchmark.py --method amem` CLI directly).

## Testing

Dry run first: ATANT core, one model (1,332 notes, ~2,700 calls, ~10–20 min
even sequential). Validates the adapter, the note_id-to-filename mapping,
and the scoring path, and gives a measured cost/latency-per-call number to
replace the estimate above before committing to the full ~23,200-note run.
No unit tests against vendored A-MEM internals; tests target `AmemRetriever`
(mapping, protocol conformance) and the parallel runner (case partitioning,
result-CSV merge) with a fake `AgenticMemorySystem`.
