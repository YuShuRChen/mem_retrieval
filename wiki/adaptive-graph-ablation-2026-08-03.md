# AdaptiveGraph ablation — the gain is lexical, not diffusion

**Date:** 2026-08-03
**Runners:** `references/evaluations/adaptive_graph_ablation.py` (LongMemEval),
`references/evaluations/atant_adaptive_ablation.py` (ATANT)
**Corpora:** `.../tag_graph/openai/gpt-oss/legacy_2026-06_unversioned` (the 2026-06
corpus behind the paper's numbers) and `data/atant/<split>/tag_graph/openai/gpt-oss`
**Output:** `artifacts/evaluation_results/ablation/` — 24 per-instance CSVs

Reviewer nMMu, and the AC after him, objected that AdaptiveGraph is not
Personalized PageRank substituted for breadth-first search. It also adds
chronological edges between conversation files, and it seeds relevance from
ontology-tag matches **plus** direct TF-IDF on file nodes. A win therefore cannot
be attributed to diffusion, which is the paper's headline claim.

This removes one component at a time from the full method. `iterations=0` leaves
the same graph and the same initial query scores with no propagation, which is
precisely the comparison the review asked for.

## Result

MRR change when the component is removed. Negative means the component was
contributing; positive means it was costing accuracy.

| dataset | − diffusion | − chronological edges | − file TF-IDF seed |
|---|---|---|---|
| LongMemEval-S (500 cases) | −0.020 | −0.001 | **−0.119** |
| ATANT core (304 q) | **+0.157** | +0.077 | −0.009 |
| ATANT stress 2 (367 q) | +0.075 | +0.027 | −0.162 |
| ATANT stress 3 (386 q) | +0.085 | +0.040 | −0.183 |
| ATANT stress 4 (380 q) | +0.049 | +0.013 | −0.169 |
| ATANT stress 5 (398 q) | +0.035 | +0.014 | −0.186 |

### LongMemEval-S, full metrics

| config | r@1 | r@3 | r@5 | MRR |
|---|---|---|---|---|
| full | 0.4624 | 0.7178 | 0.7702 | 0.7776 |
| no_diffusion | 0.4468 | 0.6993 | 0.7537 | 0.7578 |
| no_temporal | 0.4626 | 0.7257 | 0.7690 | 0.7771 |
| no_fileseed | 0.3607 | 0.6426 | 0.7237 | 0.6589 |

### LongMemEval-S, per question type (MRR, delta against full)

| question type | N | full | − diffusion | − temporal | − fileseed |
|---|---|---|---|---|---|
| knowledge-update | 78 | 0.9345 | −0.030 | −0.018 | −0.121 |
| multi-session | 133 | 0.8895 | −0.024 | −0.000 | −0.177 |
| single-session-assistant | 56 | 0.6786 | −0.009 | +0.000 | −0.086 |
| single-session-preference | 30 | 0.5181 | −0.064 | +0.022 | +0.007 |
| single-session-user | 70 | 0.9295 | −0.030 | −0.015 | −0.134 |
| temporal-reasoning | 133 | 0.5941 | +0.001 | +0.012 | −0.094 |
| **overall** | **500** | **0.7776** | **−0.020** | **−0.001** | **−0.119** |

## What this says

**Diffusion is not the source of the advantage, and on ATANT it is the source of
the deficit.** It buys 0.020 MRR on LongMemEval and costs 0.157 on ATANT core.
The paper's claim that diffusion helps large diverse stores and hurts compact
coherent ones is half supported: the harm is real and large, the help is marginal.

**The dominant component is the TF-IDF file seeding, which is lexical rather than
graph-based.** It is worth 0.119 MRR on LongMemEval and 0.16 to 0.19 across the
stress rounds, several times anything diffusion contributes. ATANT core is the
one place it does nothing (−0.009).

This independently explains the BM25 result recorded on 2026-07-02, where BM25
over notes reached 0.759 MRR against AdaptiveGraph's 0.768 on LongMemEval. If
most of AdaptiveGraph's score comes from a lexical component, a purely lexical
baseline matching it is the expected outcome, not a surprise.

**Chronological edges never help.** They are neutral on LongMemEval (−0.001) and
cost accuracy on every ATANT split, up to 0.077 on core. On temporal-reasoning,
the question type they exist for, removing them improves MRR by 0.012.

## Cross-checks

Our scoring lands close to the teammate grid the paper's tables draw from, so
these deltas should transfer:

| | this run | teammate grid | difference |
|---|---|---|---|
| AdaptiveGraph, LongMemEval-S | 0.7776 | 0.768 | +0.010 |
| AdaptiveGraph, ATANT core | 0.5461 | 0.544 | +0.002 |

A third check is more interesting. AdaptiveGraph with diffusion switched off
scores 0.7028 on ATANT core; the grid puts TagGraph-stopwords at 0.703. Turning
off propagation collapses AdaptiveGraph into a localized tag-and-lexical method,
so the two landing on the same number is what the mechanism predicts, and it
cross-validates the two implementations against each other.

## Method notes

Nothing in the data was modified. `src.evaluations.evaluate_benchmark` now
rejects any case whose haystack lists the same session twice, and 13 of the 500
LongMemEval cases do (3 of 134 in core134); the original pipeline had no such
check, so those sessions were extracted and scored twice in the runs the paper
reports. Running under the new validation would have changed the conditions, so
these runners reuse the original components instead: the loader from
`references/evaluations/longmemeval_loader.py` which zips sessions by index
without deduplication, the original `map_notes_to_sessions`, the original
`metrics.py`, and the scoring loop of the retired `offline_eval.py` verbatim.
ATANT scoring follows `atant_offline_eval.py`: content match at depth 40, strict
meaning all expected strings and any meaning at least one.

One bug is worth recording. `AdaptiveGraph` must have `_refresh_engine()` called
after construction or its knowledge graph stays empty, every search returns
nothing, and the metrics come out as a tidy row of zeros rather than an error.
The first smoke test produced exactly that.

## Limits

Single extraction model (gpt-oss). No significance testing yet, though the
per-instance CSVs support paired bootstrap directly. The LongMemEval and ATANT
columns are not on one scale: ATANT has no gold session labels and is scored by
content match, so absolute values are not comparable across the two, only the
within-dataset deltas are.
