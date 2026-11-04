# Experiment 5N: completed neural session-ranking diagnostic

**Paired runner:** `ranking_neural.py`

## Question

Can small, local neural scorers improve the ordering of the frozen Experiment
3 candidate set enough to justify the retrieval latency they add?

This is a neural extension of Experiment 5. It does not alter tag matching,
body matching, 5W fallback, hierarchy expansion, or candidate membership. The
same deterministic Experiment 5 score is the base ranker. Each neural score is
tested alone and at 25%, 50%, and 75% of the combined score. The zero-percent
condition is the unchanged deterministic baseline.
Before combination, both scores are min-max normalized over the surviving
candidate set.

For LoCoMo, each candidate is a synthetic source-session document rather than
an individual note. The follow-up audit below found that its tag prefix fills
MiniLM's input window before any note body. Treat these results as a completed
session and tag-semantics diagnostic; Experiment 5D will implement per-note tag
and body embeddings.

No generative model or remote API is used.

## Models

| Experiment name | Model | Role | Approximate FP32 weight memory |
| --- | --- | --- | ---: |
| `minilm_embedding` | `sentence-transformers/all-MiniLM-L6-v2` | Query and candidate units are encoded separately; cosine similarity is used | 90.9 MB |
| `bge_small_embedding` | `BAAI/bge-small-en-v1.5` | Query and candidate units are encoded separately; cosine similarity is used | 133.4 MB |
| `tinybert_cross_encoder` | `cross-encoder/ms-marco-TinyBERT-L2-v2` | Scores each query and candidate unit together | 17.5 MB |
| `minilm_cross_encoder` | `cross-encoder/ms-marco-MiniLM-L6-v2` | Scores each query and candidate unit together | 90.9 MB |
| `spacy_entity` | `en_core_web_sm` | Detects entities, then measures exact entity overlap | 6.1 MB of counted neural parameters |
| `minilm_nli` | `cross-encoder/nli-MiniLM2-L6-H768` | Uses entailment minus contradiction as a diagnostic score | 328.5 MB |

The NLI score is exploratory. A question is not naturally an NLI hypothesis,
so a poor result would not establish that contradiction handling is useless.
It would show that direct question-note NLI is not a good ranking signal.
BGE queries use its recommended English retrieval prefix; document text is not
prefixed.

## Where models are downloaded

Install the optional runtime from the repository root:

```bash
uv sync --extra semantic-ranking
```

This installs `sentence-transformers`, spaCy, and `en_core_web_sm` in the
repository-local `.venv/`. The spaCy model is pinned through `uv.lock`.

On the first experiment run, Hugging Face model files are downloaded to:

```text
data/model_cache/huggingface/
```

The repository ignores `data/`, so model weights cannot be committed by
accident. Pass `--model-cache PATH` to use a different location. After the
weights have been downloaded, pass `--offline` to prohibit network access and
require the local cache.

Download and smoke-test all models on five LoCoMo queries:

```bash
.venv/bin/python -m \
  src.evaluations.tag_graph.retrieval.experiments.ranking_neural \
  --benchmark locomo --smoke \
  --output-dir /tmp/ranking-neural-smoke
```

## Full run

```bash
.venv/bin/python -m \
  src.evaluations.tag_graph.retrieval.experiments.ranking_neural \
  --benchmark atant --benchmark locomo --benchmark longmemeval \
  --corpus-version relation_hierarchy_v1 \
  --offline \
  --output-dir \
  artifacts/evaluation_results/relation_hierarchy_v1/experiments/ranking_neural
```

Use repeated `--model` arguments to run only selected models. Available names
are the six experiment names in the table above.

## Timing protocol

The runner uses CPU inference by default and warms each model before recording
latency. Per-query incremental latency includes only the neural work that would
be added to retrieval:

- embedding models: encode one query and compare it with precomputed document
  vectors;
- cross encoders and NLI: score every surviving query-candidate pair;
- entity model: detect query entities and compare them with precomputed
  document entities.

Model loading and document encoding or entity extraction are recorded
separately in `models.csv` and `offline_indexing.csv`. `summary.csv` reports
mean, median, and 95th-percentile incremental query latency. Results apply to
the recorded hardware and candidate counts; they should not be treated as
universal model latency.

## Outputs

- `summary.csv`: retrieval quality and warm latency for every benchmark,
  model, neural weight, and split;
- `selected_weights.csv`: the development-selected weight for each model;
- `per_query.csv`: ranks, gold labels, candidate counts, and measured latency;
- `models.csv`: parameter count, estimated FP32 memory, and process load time;
- `offline_indexing.csv`: per-case document precomputation time;
- `run.json`: exact paths, hashes, versions, cache location, and selection
  rule; and
- `summary.md`: the selected held-out results.

## Results

The full CPU run completed on 2026-10-12 over 4,321 queries. Development chose
a 25% neural weight for both embedding models and both relevance cross
encoders. It chose 0% for direct NLI and neural entity overlap, meaning those
two signals did not beat the deterministic score on development.

### Held-out ranking quality and online cost

| Model | ATANT MRR@5 | Change | LoCoMo MRR@5 | Change | Mean LoCoMo model time | LoCoMo p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Deterministic Experiment 5 score | 0.9025 | — | 0.7928 | — | 0 ms | 0 ms |
| MiniLM embedding, 25% | 0.9069 | +0.0044 | 0.7993 | +0.0065 | **5.0 ms** | **5.5 ms** |
| BGE small embedding, 25% | 0.9065 | +0.0040 | 0.7997 | +0.0069 | 9.2 ms | 9.8 ms |
| TinyBERT cross encoder, 25% | 0.9096 | +0.0071 | 0.8011 | +0.0083 | 41.0 ms | 52.1 ms |
| MiniLM cross encoder, 25% | **0.9104** | **+0.0079** | **0.8068** | **+0.0140** | 378.4 ms | 481.2 ms |
| spaCy entity overlap, 0% selected | 0.9025 | 0 | 0.7928 | 0 | 2.6 ms if invoked | 3.2 ms if invoked |
| MiniLM NLI, 0% selected | 0.9025 | 0 | 0.7928 | 0 | 792.7 ms if invoked | 999.1 ms if invoked |

LongMemEval oracle remained at 1.0000 MRR@5 for every selected condition. Its
average candidate set contains only 1.83 sessions, so it cannot distinguish
the rankers well.

The MiniLM cross encoder produced the best held-out ordering, but its LoCoMo
gain of 0.0140 MRR@5 costs about 378 ms per query on average. TinyBERT keeps
roughly half of that MRR gain for about 41 ms. The MiniLM embedding signal has
the best speed-quality tradeoff: it improves both nontrivial benchmarks and
adds about 4–5 ms because candidate vectors are precomputed and only the query is
encoded online. BGE small is about twice as slow without a clear quality gain
over MiniLM.

Direct neural entity overlap and direct question-note NLI should be dropped in
their current forms. Every nonzero weight tested for either signal reduced
held-out MRR on ATANT and LoCoMo. NLI was also the slowest option.

### Offline preprocessing

Across the 760 benchmark cases, MiniLM document embedding took 19.2 seconds in
total and BGE small took 54.0 seconds. Neural entity extraction took 330.6
seconds because each case is indexed separately. Cross encoders and NLI do not
precompute document representations; their cost occurs during every query.

The downloaded Hugging Face cache occupies approximately 646 MB on disk for
all five Hugging Face models together. `en_core_web_sm` is installed separately
inside `.venv/` through the locked optional dependency.

### Recommendation

Use `all-MiniLM-L6-v2` at note level, with 25% as the initial weight to retune
under note and token-budget metrics. Do not deploy the current aggregated
session embedding: its LoCoMo input truncates before every note body. Keep the
deterministic ranker as a zero-latency mode. Retain TinyBERT as an optional
higher-latency comparison, and do not put MiniLM cross encoder, NLI, or the
tested entity signal on the default retrieval path.

These timings describe warm CPU inference on the recorded Apple Silicon
machine and the Experiment 3 candidate counts. The exact environment is saved
in `run.json`; raw per-query distributions are in `per_query.csv`.

## Failure and retrieval-unit audit

A follow-up audit found that the LoCoMo session embedding is truncated before
the note bodies: the aggregated tag prefix exceeds MiniLM's 256-token limit in
every session. It also confirmed that session MRR is a session-selection
diagnostic rather than the end-to-end note retrieval metric.

The detailed failure categories, examples, note-level metrics, token-budget
table, and recommended evaluation contract are saved in
`artifacts/evaluation_results/relation_hierarchy_v1/experiments/ranking_neural/failure_analysis.md`.
