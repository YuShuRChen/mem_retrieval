# Exact evidence packing audit

## Purpose

An earlier Experiment 5 implementation treated every note from an annotated
answer session as gold. LongMemEval supplies a stricter message-level
`has_answer` label. The shared adapter and current Experiment 5 now use that
exact note label. This audit maps it to the ingested note and asks whether the
marked source span is visible in a reader context.

This is a correction and downstream-readiness check for Experiment 5. It is
not a new ranking method.

## Run

Install the retrieval extras and audit one or more saved Experiment 5 outputs:

```bash
uv sync --extra semantic-ranking
uv run --extra semantic-ranking python -m \
  src.evaluations.tag_graph.retrieval.experiments.exact_evidence_packing \
  --ranking qwen3-small=artifacts/evaluation_results/relation_hierarchy_v1/experiments/ranking/selected_per_query.csv \
  --ranking gemma=artifacts/evaluation_results/reviewer_full/gemma/ranking/selected_per_query.csv \
  --output-dir artifacts/evaluation_results/reviewer_full/exact_evidence_packing
```

The runner uses `tiktoken`'s `o200k_base`, concatenates ranked notes, and
truncates the last note at 2,048, 4,096, or 8,192 tokens. It writes:

- `per_query.csv`: auditable status and evidence visibility for every saved
  ranking row;
- `summary.json`: input hashes, missing-case counts, and exact aggregates;
- `summary.md`: the compact result table.

## Metrics

- **Any evidence span:** at least one complete `has_answer` message is visible.
- **All evidence spans:** every answer-bearing note has its complete marked
  message visible.
- **Evidence recall:** mean fraction of answer-bearing notes whose complete
  marked message is visible.
- **Full-note any:** at least one answer-bearing note fits completely. This is
  stricter than necessary when the answer appears before the token boundary.
- **Started any:** some part of an answer-bearing note is visible. This is only
  a boundary diagnostic and is not evidence coverage.

Abstention cases and cases absent from a saved ranking output are counted and
reported separately. They are excluded from evidence percentages.

## Corrected Qwen Experiment 5 result

The full Qwen sweep reselected the configuration after changing both the gold
labels and token-budget objective. The winner changed from
`combined_neural50_hybrid_50` to
`combined_neural50_hybrid_50_answer0_temporal25`: 50% combined whole-note
embedding, 50% deterministic score, a 50% max-session prior, and a 25%
temporal-support signal.

| Split | Answerable cases | Budget | Any evidence span | All evidence spans | Evidence recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Development | 151 | 2,048 | 88.08% | 51.66% | 68.51% |
| Held-out evaluation | 319 | 2,048 | 87.77% | 52.04% | 69.13% |
| All completed | 470 | 2,048 | 87.87% | 51.91% | 68.93% |
| All completed | 470 | 4,096 | 94.68% | 71.70% | 83.25% |
| All completed | 470 | 8,192 | 98.30% | 88.51% | 94.08% |

The full filtered candidate list retains at least one exact evidence note for
100% of these cases. It retains every exact evidence note for 99.57%, with
mean evidence recall of 99.79%. These are candidate-ceiling numbers, not
top-20 results. At 2,048 tokens, 57 cases have no visible evidence after ranking and
packing, 169 have some but not all evidence, and 244 have all evidence. The
corresponding counts at 8,192 tokens are 8, 46, and 416.

### Fixed-count correction

The original audit labeled full saved-list coverage as `top20` whenever the
ranking input exposed an all-candidates `ranked_note_ids` column. That label
was incorrect. The true fixed top-20 Qwen3-small result over the 470 answerable
completed cases is 98.94% any evidence, 94.04% every evidence note, and 97.26%
mean evidence recall. Full-candidate coverage remains the filtering ceiling
reported above.

| Complete notes | Mean reader-visible body tokens | Any evidence | Every evidence note | Evidence recall |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 1,940 | 91.06% | 61.91% | 75.99% |
| 8 | 3,959 | 96.60% | 82.13% | 89.66% |
| 16 | 8,050 | 98.72% | 91.91% | 96.16% |
| 20 | 10,027 | 98.94% | 94.04% | 97.26% |
| 24 | 11,974 | 98.94% | 95.96% | 97.84% |

The downstream answer runner now budgets the reader-visible body after
removing generated tag headings and admits complete notes only. This differs
from the historical audit below, which counted full stored Markdown and cut
the final note at the token boundary. Historical rows remain useful for
diagnosing the frozen ordering but must not be presented as the new answering
context policy.

The remaining 2,048-token misses are concentrated in temporal reasoning,
multi-session, and preference questions. The partial-evidence cases are mostly
multi-session and temporal questions. This places the current bottleneck after
filtering: evidence notes survive, but not all of them rank early enough for a
small reader budget.

The local Qwen tree has 500 case directories, but ten still fail the published
completion rule because their count of note files differs from the adapter's
normalized interaction count. Experiment 5 therefore evaluates 490 complete
cases: 470 answerable and 20 abstention. The ten incomplete cases remain
excluded rather than being scored as failures.

## Earlier saved-ranking diagnostic

These numbers audit the saved rankings generated before the strict label fix.
They measure those orderings accurately, but the best configuration must be
selected again using the corrected labels. The corrected Qwen result above
supersedes its row here; the Gemma row remains a diagnostic of its saved order.

| Model | Completed answerable cases | Budget | Any evidence span | All evidence spans | Evidence recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-small | 470 | 2,048 | 86.60% | 49.36% | 67.11% |
| Qwen3-small | 470 | 4,096 | 94.26% | 70.85% | 82.25% |
| Qwen3-small | 470 | 8,192 | 98.09% | 89.36% | 94.19% |
| Gemma | 405 | 2,048 | 90.12% | 56.05% | 72.47% |
| Gemma | 405 | 4,096 | 95.31% | 78.52% | 87.08% |
| Gemma | 405 | 8,192 | 98.02% | 90.12% | 94.85% |

The earlier Qwen output contains 490 completed cases: 470 answerable and 20 abstention.
Ten dataset cases have no saved ranking. The Gemma output contains 423
completed cases: 405 answerable and 18 abstention. Seventy-seven dataset cases
have no saved ranking. These denominators follow the completed-case policy.

These earlier saved files retain only the top 20 notes. At 8,192 tokens, the top-20 list
ends before the budget in 3 Qwen and 9 Gemma cases. The 8,192-token results are
therefore lower bounds for those cases.

## What happened in the teammate downstream run

The supplied report evaluated the older `tag_graph` stopword-localized
retriever, not the Experiment 5 neural and deterministic ranking. Its exact
evidence coverage was much lower:

| Budget | Old retriever: any evidence | Old retriever: all evidence | GPT-4o QA, non-abstention |
| ---: | ---: | ---: | ---: |
| 2,048 | 64.9% | 31.9% | 40.3% |
| 4,096 | 78.5% | 50.9% | 56.7% |
| 8,192 | 89.4% | 68.3% | 65.2% |

Within that run, QA accuracy was about 85–90% when all evidence was present and
about 8–12% when none was present. The poor aggregate answer score is therefore
mainly explained by the older ranking failing to place complete evidence inside
the context budget. It does not measure Experiment 5 downstream accuracy.

As a rough projection only, applying the teammate run's none/some/all evidence
accuracy rates to the corrected Qwen evidence distribution gives approximately
56.6% / 72.0% / 78.1% QA at 2,048 / 4,096 / 8,192 tokens. This is not a measured
Experiment 5 answer score: the selected contexts have different distractors,
and conditional reader accuracy may change. It does show why “any evidence” is
too optimistic for downstream answering. At 2,048 tokens, any-evidence coverage
is 87.87%, while complete-evidence coverage is only 51.91%.

Reader and judge behavior remains a secondary limitation. Preference questions
were weak even with complete evidence, one reader response ran away, and the
official judge rejected some semantically acceptable variants. A human-audited
stratified sample should precede a full paid rerun.

The supplied raw BM25/TF-IDF archive contains aggregate and per-query metrics,
but not ranked document identifiers, document text, or the generating scripts.
Exact token packing for those baselines cannot be reproduced from that archive.
It would be misleading to infer their contexts from the aggregates.

Input provenance:

- teammate report SHA-256:
  `8a81c484ceb6258222189a86b8c2aec9cbd991431c72dacdc534a5fcef4629bc`
- raw lexical archive SHA-256:
  `fa9196c78078c5d080ed43966ccf12c706bc34edfb7f5cec0b662f68e9df4371`
