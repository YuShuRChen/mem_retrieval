# eval/ — graph-memory benchmark harness

End-to-end evaluator for the `python-service` graph-memory system on
LongMemEval (and similar long-horizon memory benchmarks).

## Layout

- `metrics.py` — Recall@k, MRR, Precision@k, token-level F1, latency / token meters
- `llm_client.py` — unified LLM backend (vLLM, OpenAI-compatible, dummy)
- `longmemeval_loader.py` — load LongMemEval_{S,M,L}.json, yield test cases
- `runner.py` — per-case pipeline: ingest sessions → retrieve → answer
- `run_experiment.py` — CLI driver, iterates cases, aggregates, writes CSV
- `judge.py` — LLM-as-judge correctness scorer (optional)
- `colab_pilot.ipynb` — Colab starter notebook (vLLM + Qwen2.5-7B)

## Quick start (local pilot, no GPU)

```bash
cd python-service
pip install -r eval/requirements.txt

# 50-case dry run with the dummy LLM (no model needed) — verifies the wiring
python -m eval.run_experiment \
  --dataset /path/to/longmemeval_s.json \
  --system graph_memory \
  --llm dummy \
  --limit 10 \
  --output eval/results/pilot.csv
```

## On Colab (real LLM)

Open `eval/colab_pilot.ipynb`, set runtime to T4 (free) or A100, run all.

## Systems compared

| id | description |
|---|---|
| `openclaw` | **Origin OpenClaw** — Python reimpl of `extensions/memory-core` retrieval (hybrid embedding + BM25 + MMR + temporal decay) over plain markdown notes |
| `graph_memory` | **Our modified OpenClaw** — 5W markdown notes + ontology graph in `memory_orchestrator.py` |
| `no_memory` | LLM gets only the question (lower bound, sanity check) |
| `full_history` | LLM gets the entire haystack concatenated (upper-bound-ish, often truncated) |

The headline experiment is **`openclaw` vs `graph_memory`** — same model, same
questions, same input sessions, same .md storage; the only variable is the
retrieval algorithm.

## Trace / transcript dumps

Pass `--trace-dir <path>` to keep a full audit trail per question:

```
<trace-dir>/
  <question_id>/
    trace.json          # ingested 5W, retrieval hits + scores + reasons,
                        # answer prompt + raw output, full context
    notes/  or  notes_openclaw/   # the actual .md memory files
    ontology.md         # graph_memory only
```

Use this when you need to debug why a system got something wrong, or
when writing up the experiment — `trace.json` has every prompt and
response so the run is fully reproducible / inspectable.

## LLM-as-judge

Token-F1 / EM are too brittle for free-form answers. After running, score
correctness with a stronger model:

```bash
python -m eval.judge --csv eval/results/qwen25_graph_memory.csv \
    --backend openai --model gpt-4o-mini
```

**Best practice**: the judge should be at least as strong as the model
under test, ideally stronger, to avoid self-preference bias. For Qwen2.5-7B
under test, judge with GPT-4o-mini, Claude Sonnet, or Qwen2.5-72B.

## Metrics

- **Retrieval**: Recall@k, MRR, Precision@k — measured against `answer_session_ids`
- **Answer**: token-level F1, exact match, optional LLM-judge accuracy
- **Cost**: avg latency per stage (extract / remember / retrieve / answer), token counts
