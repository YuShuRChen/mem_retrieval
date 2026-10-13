# Experiment 3: tag and note-text candidate fusion

> **Result status:** Complete for the final Qwen3-small and Gemma corpora. Only
> complete LongMemEval-S-cleaned cases are included: 490 for Qwen3-small and
> 423 for Gemma.

Report date: 2026-10-13

**Paired runner:** `tag_text_fusion.py`

## What this experiment tests

Experiment 2 showed that some questions and gold tags use different words. It
also showed that preserving all gold LoCoMo sessions through tag matching
retains almost the entire history. Experiment 3 tests whether note-body text
and the tag hierarchy's 5W facets can recover tag misses before ranking.

The candidate pipeline is:

```text
tag matches -> add note-body matches -> if still empty, add matching 5W facet
```

The tag channel uses every positive bounded-WordNet match from Experiment 2.
The body channel uses morphological token overlap against note text with the
generated tag header removed. The selected body condition requires one shared
query term. If the combined set is empty, the conservative fallback infers an
explicit `who`, `what`, `when`, `where`, or `why` category and adds units with
that tag facet.

No final ranking occurs in this experiment. Candidate provenance is retained
so later ranking can distinguish tag, body-only, and facet-only candidates.

## How to run it

From the repository root:

```bash
.venv/bin/python tools/run_retrieval_paper_experiments.py \
  --experiments 3 \
  --ingestion-model qwen3-small \
  --ingestion-model gemma \
  --benchmark atant --benchmark locomo \
  --benchmark longmemeval --benchmark longmemeval_s_cleaned \
  --output-root artifacts/evaluation_results/reviewer_full
```

The runner writes one independent result tree per model under
`artifacts/evaluation_results/reviewer_full/<model>/tag_text_fusion/`.

## Metrics

- **At least one gold** measures whether any annotated evidence survives.
- **Every gold** measures whether all annotated evidence survives.
- **Mean gold recall** is the average fraction of annotated sources retained.
- **Mean candidates** counts notes for ATANT and sessions for the other
  benchmarks.
- **Corpus removed** measures how much material is excluded before ranking.

Seven LoCoMo queries have no valid mapped gold session and are excluded, so its
denominator is 1,979.

## Recovery progression

The table shows how each selected stage changes at-least-one-gold coverage.
`Tag + body + 5W` is the frozen Experiment 3 output.

| Model | Benchmark | Tag only | Tag + body | Tag + body + empty-only 5W |
| --- | --- | ---: | ---: | ---: |
| Qwen3-small | ATANT | 88.28% | 95.26% | **97.98%** |
| Qwen3-small | LoCoMo | 100.00% | 100.00% | **100.00%** |
| Qwen3-small | LongMemEval oracle | 99.60% | 100.00% | **100.00%** |
| Qwen3-small | LongMemEval-S-cleaned | 99.39% | 100.00% | **100.00%** |
| Gemma | ATANT | 84.20% | 95.64% | **98.26%** |
| Gemma | LoCoMo | 100.00% | 100.00% | **100.00%** |
| Gemma | LongMemEval oracle | 99.00% | 100.00% | **100.00%** |
| Gemma | LongMemEval-S-cleaned | 99.53% | 100.00% | **100.00%** |

For ATANT, the body channel recovers 128 Qwen and 210 Gemma tag-only misses.
The empty-only 5W fallback recovers another 50 Qwen and 48 Gemma queries. The
selected filter leaves 37 Qwen and 32 Gemma ATANT queries without a gold note.
Because fusion uses a union, it causes no at-least-one-gold regressions.

The body channel recovers every remaining any-gold miss in both LongMemEval
variants for both ingestion models. The 5W fallback is neutral there because
the tag-plus-body candidate set is already nonempty.

## Selected filter: coverage and cost

| Model | Benchmark | Evaluable | At least one gold | Every gold | Mean gold recall | Mean candidates | Corpus removed |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-small | ATANT | 1,835 | 97.98% | 83.27% | 89.57% | 2.49 notes | 60.13% |
| Qwen3-small | LoCoMo | 1,979 | 100.00% | 99.95% | 99.97% | 27.61 sessions | 0.36% |
| Qwen3-small | LongMemEval oracle | 500 | 100.00% | 99.00% | 99.56% | 1.89 sessions | 0.44% |
| Qwen3-small | LongMemEval-S-cleaned | 490 | 100.00% | 98.98% | 99.55% | 37.68 sessions | 20.75% |
| Gemma | ATANT | 1,835 | 98.26% | 83.60% | 89.83% | 2.55 notes | 59.21% |
| Gemma | LoCoMo | 1,979 | 100.00% | 100.00% | 100.00% | 27.61 sessions | 0.37% |
| Gemma | LongMemEval oracle | 500 | 100.00% | 99.20% | 99.66% | 1.89 sessions | 0.34% |
| Gemma | LongMemEval-S-cleaned | 423 | 100.00% | 99.29% | 99.72% | 36.73 sessions | 22.67% |

The selected filter reaches the high-recall goal, but candidate cost differs by
benchmark. ATANT gains substantial coverage while still removing about 60% of
notes. LoCoMo retains virtually every session. S-cleaned reaches 100% any-gold
coverage but retains roughly 77% to 79% of sessions, so ranking must do most of
the remaining work.

## Broader 5W policies

Broader facet expansion establishes a coverage ceiling but retains more of
each case.

| Model | ATANT 5W policy | At least one gold | Every gold | Mean candidates | Corpus removed |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen3-small | Empty only | 97.98% | 83.27% | 2.49 | 60.13% |
| Qwen3-small | When candidates <= 1 | 99.18% | 90.25% | 3.39 | 45.44% |
| Qwen3-small | Always | 99.62% | 95.80% | 4.30 | 31.96% |
| Gemma | Empty only | 98.26% | 83.60% | 2.55 | 59.21% |
| Gemma | When candidates <= 1 | 99.24% | 89.81% | 3.43 | 44.67% |
| Gemma | Always | 99.67% | 94.88% | 4.39 | 30.38% |

The empty-only policy is selected because it recovers most misses without
turning a broad 5W category into an unconditional candidate expansion. The
other rows remain useful ablations and upper bounds.

## Conclusion

Note-body matching and conservative 5W fallback recover most tag vocabulary
misses. The selected filter reaches 97.98% and 98.26% any-gold coverage on the
hardest benchmark and 100% on the other three benchmark conditions. It does
not solve candidate reduction for LoCoMo or S-cleaned; the ranking experiments
must determine whether the retained provenance, content, hierarchy, and graph
signals can place the gold evidence early.

### Frozen output passed to ranking

1. Select every positive bounded-WordNet tag match as tier 1.
2. Add every note-body match with at least one normalized shared query term;
   body-only candidates are tier 2.
3. If the combined set is empty, infer the explicit 5W question category and
   add units carrying that facet as tier 3.
4. Retain tag, body, and facet provenance for ranking.

## Source artifacts

- `artifacts/evaluation_results/reviewer_full/qwen3-small/tag_text_fusion/`
- `artifacts/evaluation_results/reviewer_full/gemma/tag_text_fusion/`
