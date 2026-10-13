# Experiment 5: ranking units, representations, signals, and weights

> **Result status:** Complete for the final Qwen3-small and Gemma corpora.
> The runs include all 490 completed Qwen3-small and 423 completed Gemma
> LongMemEval-S-cleaned cases. Each ingestion model is selected independently.
> See `../EXPERIMENTS.md` for the canonical command and metric definitions.


Report date: 2026-10-13

**Runner:** `ranking.py`

**Status:** Complete on the frozen paper ATANT, LoCoMo, LongMemEval-oracle,
and completed LongMemEval-S-cleaned corpora for both ingestion models.

## Result verification

The saved complete run and a separate saved run over ATANT, LoCoMo, and
LongMemEval oracle have identical dataset hashes, ingestion manifest
identities, query populations, 93 ranking configurations, MiniLM revision,
token budgets, selected configuration, and retrieval metrics on every
overlapping benchmark. Only measured wall-clock times differ. Experiments
1–4 also reproduce the same frozen-corpus behavior. The complete run is
therefore the accepted Qwen3-small paper result. The Gemma bundle independently
contains all four benchmarks and 93 configurations. Its benchmark hashes,
Gemma manifest fingerprints, role-aware LongMemEval identity, MiniLM revision,
and 423-case completion denominator match the current corpus. Gemma's selected
condition uniquely maximizes the primary development metric, so the later
every-gold tie breaker cannot alter its selection.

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

The Qwen3-small selected score is:

```text
base(note) = 0.50 * normalized deterministic score
           + 0.50 * normalized combined tag-and-body embedding similarity

session(session_id) = max(base(note) for notes in that session)

final(note) = 0.50 * base(note) + 0.50 * session(note.session_id)
```

Gemma independently selects the same base and session prior plus 10%
query-sensitive temporal evidence:

```text
temporal_base(note) = 0.90 * base(note) + 0.10 * temporal(note)
session(session_id) = max(temporal_base(note) for notes in that session)
final(note) = 0.50 * temporal_base(note) + 0.50 * session(note.session_id)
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

Run the same command with `--ingestion-model gemma` and the corresponding
`reviewer_full/gemma/ranking` output directory for the independent Gemma
condition. Selection is performed separately within each output directory.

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

### Qwen3-small

| Configuration | Hit at 2,048 tokens | Recall at 2,048 | Note MRR@20 | Hit@5 |
| --- | ---: | ---: | ---: | ---: |
| **50% combined embedding + 50% deterministic, 50% max-session prior** | **96.46%** | 59.73% | 0.8508 | 92.13% |
| Selected base + 25% temporal | 96.45% | 59.66% | 0.8510 | 92.20% |
| Selected base + 10% temporal | 96.43% | **59.74%** | 0.8524 | 92.29% |
| Selected base + 10% answer-bearing | 96.41% | 59.69% | 0.8526 | 92.15% |
| Selected base + 10% answer-bearing + 10% temporal | 96.39% | 59.70% | 0.8541 | 92.27% |
| Selected base + 25% answer-bearing | 96.39% | 59.67% | **0.8550** | 92.20% |

### Gemma

| Configuration | Hit at 2,048 tokens | Recall at 2,048 | Note MRR@20 | Hit@5 |
| --- | ---: | ---: | ---: | ---: |
| **Selected base + 10% temporal** | **96.99%** | **60.90%** | 0.8586 | 92.85% |
| Selected base + 10% answer-bearing | 96.96% | 60.90% | 0.8579 | 92.69% |
| Selected base | 96.96% | 60.90% | 0.8568 | 92.71% |
| Selected base + 10% answer-bearing + 10% temporal | 96.92% | 60.86% | 0.8599 | 92.83% |
| Selected base + 25% answer-bearing | 96.89% | 60.87% | 0.8597 | 92.71% |
| Selected base + 25% answer-bearing + 10% temporal | 96.83% | 60.81% | **0.8624** | **92.87%** |

Qwen3-small selects the unmodified hybrid; Gemma selects the same architecture
with 10% temporal evidence. Pass 1 note classifications are not persisted in
the published notes, so the answer-bearing feature is a transparent penalty
for question-only note bodies rather than a hidden ingestion label.

## Held-out results

### Selected ranker by benchmark

| Model | Benchmark | Evaluable queries | Candidate ceiling, any gold | MRR@20 | Hit@1 | Hit@5 | Hit@20 | Hit at 2,048 tokens | Hit at 4,096 tokens |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-small | ATANT | 1,306 | 97.93% | 0.9116 | 85.38% | 97.86% | 97.93% | 97.93% | 97.93% |
| Qwen3-small | LoCoMo | 893 | 100.00% | 0.5481 | 39.98% | 74.58% | 89.14% | 88.91% | 93.17% |
| Qwen3-small | LongMemEval oracle | 343 | 100.00% | 1.0000 | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| Qwen3-small | LongMemEval S-cleaned | 332 | 100.00% | 0.9391 | 91.57% | 97.59% | 99.70% | 95.18% | 97.59% |
| Gemma | ATANT | 1,306 | 98.16% | 0.9165 | 86.06% | 98.09% | 98.16% | 98.16% | 98.16% |
| Gemma | LoCoMo | 893 | 100.00% | 0.5789 | 44.01% | 75.92% | 90.93% | 91.60% | 95.41% |
| Gemma | LongMemEval oracle | 343 | 100.00% | 1.0000 | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| Gemma | LongMemEval S-cleaned | 290 | 100.00% | 0.9393 | 91.38% | 97.59% | 99.66% | 95.17% | 97.93% |

Qwen3-small macro exact-source coverage is 95.51% at 2,048 tokens and 97.17%
at 4,096 tokens; its query-weighted values are 95.06% and 96.66%. Gemma reaches
96.23% and 97.88% macro coverage, or 96.01% and 97.49% when queries are weighted
equally. These are evidence-coverage results, not answer accuracy.
These are evidence-coverage results, not answer accuracy.

ATANT's remaining 2.07% for Qwen3-small and 1.84% for Gemma cannot be recovered by ranking because the gold note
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
2,048 proxy tokens 95.71%. Gemma has 423 complete cases and 77 partial cases;
its all-query result uses 423/423 evaluable cases: MRR@20 0.9443, Hit@5 98.11%,
and exact-source hit within 2,048 proxy tokens 95.98%.

### LoCoMo improvement over deterministic note ranking

| Model | Ranker | MRR@20 | Hit@1 | Hit@5 | Hit@10 | Hit@20 | Hit at 2,048 tokens | Recall at 2,048 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-small | Deterministic note score | 0.5205 | 42.11% | 64.39% | 73.12% | 80.07% | 78.95% | 73.85% |
| Qwen3-small | **Selected semantic hybrid** | **0.5481** | 39.98% | **74.58%** | **83.54%** | **89.14%** | **88.91%** | **84.23%** |
| Gemma | Deterministic note score | 0.5362 | 43.23% | 67.19% | 75.70% | 80.29% | 81.08% | 76.00% |
| Gemma | **Selected semantic hybrid** | **0.5789** | **44.01%** | **75.92%** | **84.55%** | **90.93%** | **91.60%** | **87.05%** |

The hybrid's main benefit appears when the answer model can receive several
short notes. Qwen3-small gives up 2.13 points at rank 1 but gains 9.96 points at
2,048 tokens. Gemma improves both rank 1 and 2,048-token coverage, by 0.78 and
10.52 points respectively. This is why MRR alone is not the final criterion.

### Retrieval unit on LoCoMo

All rows below use a 50/50 deterministic and combined-embedding base.

| Model | Strategy | MRR@20 | Hit@5 | Hit@20 | Hit at 2,048 tokens | Recall at 2,048 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-small | Note first | 0.5316 | 69.43% | 85.44% | 84.77% | 80.06% |
| Qwen3-small | Session first | 0.5129 | 66.18% | 76.04% | 77.38% | 71.88% |
| Qwen3-small | One note per session in rounds | 0.4580 | 52.63% | 61.70% | 60.13% | 53.35% |
| Qwen3-small | Hybrid, 25% max-session prior | 0.5426 | 72.00% | 88.35% | 88.47% | 83.73% |
| Qwen3-small | **Hybrid, 50% max-session prior** | **0.5481** | 74.58% | **89.14%** | **88.91%** | **84.23%** |
| Qwen3-small | Hybrid, 50% top-three-mean prior | 0.5450 | **74.69%** | 89.03% | 88.69% | 83.94% |
| Gemma | Note first | 0.5608 | 71.33% | 86.00% | 86.45% | 81.83% |
| Gemma | Session first | 0.5379 | 66.97% | 77.38% | 81.52% | 76.18% |
| Gemma | One note per session in rounds | 0.4954 | 56.44% | 64.50% | 64.61% | 58.08% |
| Gemma | Hybrid, 25% max-session prior | 0.5710 | 74.58% | 89.14% | 90.15% | 85.62% |
| Gemma | **Hybrid, 50% max-session prior** | **0.5761** | 75.92% | **90.59%** | **91.38%** | **86.76%** |
| Gemma | Hybrid, 50% top-three-mean prior | 0.5679 | **76.15%** | 89.70% | 90.15% | 85.63% |

Forcing different sessions is harmful because several notes from one relevant
session can jointly contain the answer. The best design keeps global note
ranking and uses the session only as a soft prior. Maximum aggregation is
slightly better than averaging the best three notes.

### Embedding representation on LoCoMo

These pure embedding rows isolate what the neural representation itself can
find. The selected hybrid is included for scale.

| Model | Representation | MRR@20 | Hit@5 | Hit at 2,048 tokens |
| --- | --- | ---: | ---: | ---: |
| Qwen3-small | Tags only | 0.2053 | 30.46% | 59.80% |
| Qwen3-small | Note body only | 0.2564 | 38.52% | 65.73% |
| Qwen3-small | Separate tag/body, equal score | 0.2964 | 43.90% | 70.55% |
| Qwen3-small | Tags and body in one contextual input | **0.3641** | **51.62%** | **74.92%** |
| Qwen3-small | Deterministic note score | 0.5205 | 64.39% | 78.95% |
| Qwen3-small | Selected combined hybrid | **0.5481** | **74.58%** | **88.91%** |
| Gemma | Tags only | 0.1923 | 30.46% | 61.70% |
| Gemma | Note body only | 0.2564 | 38.52% | 68.20% |
| Gemma | Separate tag/body, equal score | 0.3174 | 46.70% | 72.12% |
| Gemma | Tags and body in one contextual input | **0.3778** | **53.42%** | **78.16%** |
| Gemma | Deterministic note score | 0.5362 | 67.19% | 81.08% |
| Gemma | Selected combined hybrid | **0.5789** | **75.92%** | **91.60%** |

Semantic similarity is useful as complementary evidence. It is substantially
weaker as the entire ranker. Putting tags and body in one input works better
than embedding them separately, which suggests the tag paths help MiniLM
interpret the note rather than acting as a sufficient retrieval field alone.

### LoCoMo token-budget curve

| Model | Budget | At least one exact-source note | Mean exact-source recall | Notes packed | Distinct sessions | Tokens used |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-small | 512 | 71.67% | 66.45% | 5.36 | 2.43 | 504 |
| Qwen3-small | 1,024 | 83.54% | 77.48% | 10.44 | 3.49 | 1,016 |
| Qwen3-small | 2,048 | 88.91% | 84.23% | 20.92 | 5.53 | 2,041 |
| Qwen3-small | 4,096 | 93.17% | 89.10% | 41.75 | 8.96 | 4,089 |
| Gemma | 512 | 76.60% | 70.37% | 6.00 | 2.60 | 505 |
| Gemma | 1,024 | 85.44% | 79.61% | 11.90 | 3.88 | 1,016 |
| Gemma | 2,048 | 91.60% | 87.05% | 23.89 | 6.24 | 2,040 |
| Gemma | 4,096 | 95.41% | 91.98% | 47.99 | 10.24 | 4,088 |

A larger note cutoff is justified because the notes are much smaller than full
sessions. The answer model can receive about 21 notes from 5.5 sessions at
2,048 proxy tokens. A fixed `@5` therefore understates the evidence that fits
in the same context, while session MRR overstates it by crediting the whole
session when only individual notes are sent.

### LoCoMo question types

| Model | Type | Queries | MRR@20 | Hit@5 | Hit at 2,048 tokens | Hit at 4,096 tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-small | 1 | 143 | 0.4731 | 68.53% | 83.92% | 89.51% |
| Qwen3-small | 2 | 155 | 0.6641 | 80.65% | 90.97% | 92.90% |
| Qwen3-small | 3 | 37 | 0.1952 | 32.43% | 64.86% | 72.97% |
| Qwen3-small | 4 | 360 | 0.5795 | 78.89% | 92.22% | 96.39% |
| Qwen3-small | 5 | 198 | 0.5204 | 74.24% | 89.39% | 93.94% |
| Gemma | 1 | 143 | 0.5183 | 73.43% | 89.51% | 93.01% |
| Gemma | 2 | 155 | 0.7259 | 83.87% | 93.55% | 96.13% |
| Gemma | 3 | 37 | 0.2343 | 43.24% | 78.38% | 89.19% |
| Gemma | 4 | 360 | 0.5966 | 80.00% | 93.89% | 97.22% |
| Gemma | 5 | 198 | 0.5399 | 70.20% | 89.90% | 94.44% |

Type 3 is the clearest remaining ranking gap for both models. At 2,048 tokens,
Qwen3-small misses 99 LoCoMo queries and Gemma misses 75. Every one still has
gold notes in the candidate set, so these are ranking or packing failures.
Qwen3-small misses 13 of 37 Type 3 queries; Gemma misses 8.

## Cost and truncation

| Model | Benchmark | Combined notes indexed | Combined indexing time | Combined inputs truncated | Embedding query time | Total shared query work |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-small | ATANT | 1,563 | 6.16 s | 3 (0.19%) | 4.33 ms | 7.27 ms |
| Qwen3-small | LoCoMo | 5,882 | 14.76 s | 6 (0.10%) | 6.40 ms | 219.82 ms |
| Qwen3-small | LongMemEval oracle | 5,484 | 34.15 s | 5,366 (97.85%) | 5.61 ms | 15.99 ms |
| Qwen3-small | LongMemEval S-cleaned | 121,789 | 968.58 s | 109,979 (90.30%) | See CSV | See CSV |
| Gemma | ATANT | 1,563 | 5.47 s | 1 (0.06%) | 2.76 ms | 4.26 ms |
| Gemma | LoCoMo | 5,882 | 13.36 s | 0 (0.00%) | 3.84 ms | 105.05 ms |
| Gemma | LongMemEval oracle | 5,484 | 40.75 s | 5,311 (96.85%) | 3.74 ms | 9.71 ms |
| Gemma | LongMemEval S-cleaned | 105,034 | 714.72 s | 91,705 (87.31%) | 3.91 ms | 270.01 ms |

The experiment builds tag, body, and combined indexes to compare
representations. A production implementation of the selected condition only
needs the combined index. A float32 combined LoCoMo index would contain about
8.6 MiB of vectors before index overhead. The selected final ordering itself
adds about 0.38 ms per LoCoMo query; most measured time is the current Python
deterministic feature extraction over roughly 517 retained notes. The neural
query embedding adds about 6.4 ms for Qwen3-small and 3.8 ms for Gemma on CPU
after offline indexing.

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

Qwen3-small reaches 88.91% exact-source coverage on held-out LoCoMo at 2,048
proxy tokens and 93.17% at 4,096. Gemma reaches 91.60% and 95.41%. The
remaining misses are ranking or packing failures rather than filtering
failures. Experiment 6 tests graph signals against each model's independently
selected baseline, with particular attention to Type 3. Experiment 11 must
then measure whether the retrieved note sets actually support correct answers.
