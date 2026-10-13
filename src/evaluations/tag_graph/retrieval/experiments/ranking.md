# Experiment 5: ranking units, representations, signals, and weights

> **Result status:** Verified Qwen3-small result on the frozen paper corpus.
> The complete run includes all 490 completed LongMemEval-S-cleaned cases.
> Gemma remains pending and will be reported as a separate model condition.
> See `../EXPERIMENTS.md` for the canonical command and metric definitions.


Report date: 2026-10-12

**Runner:** `ranking.py`

**Status:** Complete on the frozen `relation_hierarchy_v1` Qwen3-small ATANT,
LoCoMo, LongMemEval-oracle, and completed LongMemEval-S-cleaned corpora.

## Result verification

The saved complete run and a separate saved run over ATANT, LoCoMo, and
LongMemEval oracle have identical dataset hashes, ingestion manifest
identities, query populations, 93 ranking configurations, MiniLM revision,
token budgets, selected configuration, and retrieval metrics on every
overlapping benchmark. Only measured wall-clock times differ. Experiments
1–4 also reproduce the same frozen-corpus behavior. The complete run is
therefore the accepted Qwen3-small paper result.

## Question

After Experiment 3 creates candidates, which notes should be sent to an answer
model, and in what order? This experiment compares note-first, session-first,
session-diverse, and soft note/session hybrid ranking. It also compares tag,
note-body, and combined embeddings and tests deterministic, temporal, and
answer-bearing signals.

The primary labels are exact annotated source notes. Session MRR is retained
only as a diagnostic. Downstream answer accuracy and answer-equivalent but
unannotated notes belong to Experiment 11.

## Method

The Experiment 3 filter is frozen. ATANT candidates are notes. LoCoMo and
LongMemEval candidates are first selected as source sessions and then expanded
to every ingested note in those sessions. Gold annotations never enter
candidate generation or scoring.

Each candidate note receives:

1. a deterministic score with 25% lexical evidence, 25% tag evidence, and 50%
   structured evidence such as entity, date, status, and concept proximity;
2. cosine similarity between the query and one MiniLM embedding of
   `Tags: <paths>\nNote: <body>`; and
3. for hybrid conditions, a bounded prior from the highest-scoring note in the
   same source session.

The selected score is:

```text
base(note) = 0.50 * normalized deterministic score
           + 0.50 * normalized combined tag-and-body embedding similarity

session(session_id) = max(base(note) for notes in that session)

final(note) = 0.50 * base(note) + 0.50 * session(note.session_id)
```

ATANT assigns each note its own session ID, so the session prior does not alter
its order. Development selection maximizes macro exact-source Hit within 2,048
proxy tokens, then macro gold recall within 2,048 tokens, macro every-gold
coverage within 2,048 tokens, note MRR@20, and Hit@5. The sweep contains 93
configurations. It tests neural weights of 25%, 50%, 75%, and 100%; session
priors of 25% and 50%; maximum and top-three-mean session aggregation; and
answer-bearing and temporal weights of 0%, 10%, and 25% around the selected
architecture.

## How to run

From the repository root:

```bash
.venv/bin/python -m src.evaluations.tag_graph.retrieval.experiments.ranking \
  --benchmark atant --benchmark locomo --benchmark longmemeval \
  --benchmark longmemeval_s_cleaned \
  --ingestion-model qwen3-small \
  --corpus-version main \
  --output-dir \
  artifacts/evaluation_results/reviewer_full/qwen3-small/ranking
```

The default run is offline and requires the model to exist locally. To download
it once, add `--allow-download`. Hugging Face files are stored under
`data/model_cache/huggingface/`; they are excluded from Git. This run used
`sentence-transformers/all-MiniLM-L6-v2`, cached snapshot
`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, on CPU. The model accounts for
about 90.9 MB of FP32 parameters and its resolved cache is about 175 MB. The
whole shared cache is about 646 MB because it also contains models from the
earlier neural diagnostic.

The output directory contains `summary.csv`, `per_query.csv`,
`selected_per_query.csv`, `queries.csv`, `development_selection.csv`,
`offline_indexing.csv`, `selected.json`, `run.json`, and a generated
`summary.md`. The CSV files contain the full tables behind this report.

## Development selection

| Configuration | Hit at 2,048 tokens | Recall at 2,048 | Note MRR@20 | Hit@5 |
| --- | ---: | ---: | ---: | ---: |
| **50% combined embedding + 50% deterministic, 50% max-session prior** | **96.46%** | 59.73% | 0.8508 | 92.13% |
| Selected base + 25% temporal | 96.45% | 59.66% | 0.8510 | 92.20% |
| Selected base + 10% temporal | 96.43% | **59.74%** | 0.8524 | 92.29% |
| Selected base + 10% answer-bearing | 96.41% | 59.69% | 0.8526 | 92.15% |
| Selected base + 10% answer-bearing + 10% temporal | 96.39% | 59.70% | 0.8541 | 92.27% |
| Selected base + 25% answer-bearing | 96.39% | 59.67% | **0.8550** | 92.20% |

The auxiliary signals slightly improve some secondary metrics, but the frozen
selection rule chooses the unmodified hybrid because it has the highest
primary 2,048-token coverage. Pass 1 note classifications are not persisted in
the published notes, so the answer-bearing feature is a transparent penalty
for question-only note bodies rather than a hidden ingestion label.

## Held-out results

### Selected ranker by benchmark

| Benchmark | Evaluable queries | Candidate ceiling, any gold | MRR@20 | Hit@1 | Hit@5 | Hit@20 | Hit at 2,048 tokens | Hit at 4,096 tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ATANT | 1,306 | 97.93% | 0.9116 | 85.38% | 97.86% | 97.93% | 97.93% | 97.93% |
| LoCoMo | 893 | 100.00% | 0.5481 | 39.98% | 74.58% | 89.14% | 88.91% | 93.17% |
| LongMemEval oracle | 343 | 100.00% | 1.0000 | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| LongMemEval S-cleaned | 332 | 100.00% | 0.9391 | 91.57% | 97.59% | 99.70% | 95.18% | 97.59% |

The macro exact-source coverage is 95.51% at 2,048 tokens and 97.17% at 4,096
tokens. Weighting every query equally gives 95.06% and 96.66%, respectively.
These are evidence-coverage results, not answer accuracy.

ATANT's remaining 2.07% cannot be recovered by ranking because the gold note
did not survive the frozen filter. LongMemEval oracle is intentionally
non-discriminative: its candidates have already been restricted to annotated
evidence, so every ranker finds a gold note first.

### LongMemEval-S-cleaned completion rule

The local Qwen3-small corpus contains 500 case directories, but only 490 are
complete. A case is counted only when its number of indexed note files equals
the number of source interactions in that benchmark case. The ten partial
directories are `a40e080f`, `b759caee`, `505af2f5`, `gpt4_8279ba03`,
`2133c1b5_abs`, `a3045048`, `gpt4_5438fa52`, `603deb26`, `c2ac3c61`, and
`8cf4d046`. This rule is applied before split assignment and metric
aggregation. The all-query selected-ranker result therefore uses 490/490
evaluable cases: MRR@20 0.9439, Hit@5 97.35%, and exact-source hit within
2,048 proxy tokens 95.71%.

### LoCoMo improvement over deterministic note ranking

| Ranker | MRR@20 | Hit@1 | Hit@5 | Hit@10 | Hit@20 | Hit at 2,048 tokens | Recall at 2,048 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Deterministic note score | 0.5205 | **42.11%** | 64.39% | 73.12% | 80.07% | 78.95% | 73.85% |
| **Selected semantic hybrid** | **0.5481** | 39.98% | **74.58%** | **83.54%** | **89.14%** | **88.91%** | **84.23%** |

The hybrid gives up 2.13 points at rank 1 but makes a much larger gain when the
answer model can receive several short notes. At 2,048 tokens it gains 100
LoCoMo queries and loses 11 relative to the deterministic ranker. At Hit@5 it
gains 115 and loses 24. This is why MRR alone is not the final criterion.

### Retrieval unit on LoCoMo

All rows below use a 50/50 deterministic and combined-embedding base.

| Strategy | MRR@20 | Hit@5 | Hit@20 | Hit at 2,048 tokens | Recall at 2,048 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Note first | 0.5316 | 69.43% | 85.44% | 84.77% | 80.06% |
| Session first | 0.5129 | 66.18% | 76.04% | 77.38% | 71.88% |
| One note per session in rounds | 0.4580 | 52.63% | 61.70% | 60.13% | 53.35% |
| Hybrid, 25% max-session prior | 0.5426 | 72.00% | 88.35% | 88.47% | 83.73% |
| **Hybrid, 50% max-session prior** | **0.5481** | 74.58% | **89.14%** | **88.91%** | **84.23%** |
| Hybrid, 50% top-three-mean prior | 0.5450 | **74.69%** | 89.03% | 88.69% | 83.94% |

Forcing different sessions is harmful because several notes from one relevant
session can jointly contain the answer. The best design keeps global note
ranking and uses the session only as a soft prior. Maximum aggregation is
slightly better than averaging the best three notes.

### Embedding representation on LoCoMo

These pure embedding rows isolate what the neural representation itself can
find. The selected hybrid is included for scale.

| Representation | MRR@20 | Hit@5 | Hit at 2,048 tokens |
| --- | ---: | ---: | ---: |
| Tags only | 0.2053 | 30.46% | 59.80% |
| Note body only | 0.2564 | 38.52% | 65.73% |
| Separate tag/body, equal score | 0.2964 | 43.90% | 70.55% |
| Tags and body in one contextual input | **0.3641** | **51.62%** | **74.92%** |
| Deterministic note score | 0.5205 | 64.39% | 78.95% |
| Selected combined hybrid | **0.5481** | **74.58%** | **88.91%** |

Semantic similarity is useful as complementary evidence. It is substantially
weaker as the entire ranker. Putting tags and body in one input works better
than embedding them separately, which suggests the tag paths help MiniLM
interpret the note rather than acting as a sufficient retrieval field alone.

### LoCoMo token-budget curve

| Budget | At least one exact-source note | Mean exact-source recall | Notes packed | Distinct sessions | Tokens used |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 71.67% | 66.45% | 5.36 | 2.43 | 504 |
| 1,024 | 83.54% | 77.48% | 10.44 | 3.49 | 1,016 |
| 2,048 | 88.91% | 84.23% | 20.92 | 5.53 | 2,041 |
| 4,096 | 93.17% | 89.10% | 41.75 | 8.96 | 4,089 |

A larger note cutoff is justified because the notes are much smaller than full
sessions. The answer model can receive about 21 notes from 5.5 sessions at
2,048 proxy tokens. A fixed `@5` therefore understates the evidence that fits
in the same context, while session MRR overstates it by crediting the whole
session when only individual notes are sent.

### LoCoMo question types

| Type | Queries | MRR@20 | Hit@5 | Hit at 2,048 tokens | Hit at 4,096 tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 143 | 0.4731 | 68.53% | 83.92% | 89.51% |
| 2 | 155 | 0.6641 | 80.65% | 90.97% | 92.90% |
| 3 | 37 | 0.1952 | 32.43% | 64.86% | 72.97% |
| 4 | 360 | 0.5795 | 78.89% | 92.22% | 96.39% |
| 5 | 198 | 0.5204 | 74.24% | 89.39% | 93.94% |

Type 3 is the clearest remaining ranking gap. At 2,048 tokens 99 LoCoMo
queries miss exact-source evidence. All 99 still have gold notes in the
candidate set, so these are ranking or packing failures rather than filtering
failures. Type 3 misses 13 of 37 queries; the other miss counts are 23, 14, 28,
and 21 for Types 1, 2, 4, and 5.

## Cost and truncation

| Benchmark | Combined notes indexed | Combined indexing time | Combined inputs truncated | Embedding query time | Total shared query work |
| --- | ---: | ---: | ---: | ---: | ---: |
| ATANT | 1,563 | 6.16 s | 3 (0.19%) | 4.33 ms | 7.27 ms |
| LoCoMo | 5,882 | 14.76 s | 6 (0.10%) | 6.40 ms | 219.82 ms |
| LongMemEval oracle | 5,484 | 34.15 s | 5,366 (97.85%) | 5.61 ms | 15.99 ms |
| LongMemEval S-cleaned | 121,789 | 968.58 s | 109,979 (90.30%) | See CSV | See CSV |

The experiment builds tag, body, and combined indexes to compare
representations. A production implementation of the selected condition only
needs the combined index. A float32 combined LoCoMo index would contain about
8.6 MiB of vectors before index overhead. The selected final ordering itself
adds about 0.38 ms per LoCoMo query; most measured time is the current Python
deterministic feature extraction over roughly 517 retained notes. The neural
query embedding adds about 6.4 ms on CPU after offline indexing.

A longer-context embedding model is not justified for LoCoMo or ATANT because
only 0.10% and 0.19% of combined note inputs truncate. LongMemEval's high
truncation rate is real, but the oracle candidate set already yields 100% first
hit and cannot measure a quality gain from a longer model. Note-boundary
session aggregation supplies the useful hierarchical comparison without
reintroducing the earlier full-session truncation problem.

Token budgets use the MiniLM tokenizer as a reproducible proxy because the
answer model has not been selected. Experiment 11 must recompute packing with
the answer model tokenizer.

## Conclusion

Experiment 5 selects individual-note retrieval with a combined tag-and-body
embedding, an equal deterministic/semantic mixture, and a 50% prior from the
best note in the same source session. The session signal helps when it remains
a soft prior; hard session-first ordering and forced session diversity both
reduce coverage.

The result reaches 88.91% exact-source coverage on held-out LoCoMo at 2,048
proxy tokens and 93.17% at 4,096. This is below the desired 95% LoCoMo target,
and the remaining misses are now ranking failures rather than filtering
failures. Experiment 6 should rerun graph signals at the note level against
this baseline, with particular attention to Type 3 queries and the 99
2,048-token misses. Experiment 11 must then measure whether the retrieved note
sets actually support correct answers.
