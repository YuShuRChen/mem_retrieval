# Graded filter scoring

## Question

Can TagGraph assign a useful initial score during filtering so that a note
matched only by a broad, shallow level ranks below a note supported by a
longer path, multiple hierarchy levels, a rarer tag, or independent lexical
and body evidence?

This experiment scores every note without using gold labels. Gold labels are
applied afterward to measure how quickly each scoring rule reaches the final
required note. It uses the Qwen3-small `relation_hierarchy_v1` corpus and all
499 complete local S-Cleaned cases.

## Run

```bash
.venv/bin/python -m \
  src.evaluations.tag_graph.retrieval.experiments.graded_filter_scoring \
  --corpus-root data/four_pass_ingestion/relation_hierarchy_v1 \
  --output-dir \
  artifacts/evaluation_results/reviewer_full/qwen3-small/graded_filter_scoring
```

The complete run took 399.9 seconds with local MiniLM weights and reusable
tag/body embedding caches. It writes `per_query.csv`, `summary.csv`,
`development_selection.csv`, `selected.json`, and `run.json`.

## Strategies

The final sweep contains 24 continuous, pure-tier, and tier-plus-within-tier
strategies. The families are summarized below.

| Strategy | Initial score being tested |
| --- | --- |
| `level_max` | Highest similarity to any independent tag level; current dense baseline. |
| `full_path` | Similarity to the complete hierarchy path as one string. |
| `leaf_level` | Similarity to only the deepest hierarchy component. |
| `depth_bonus` | Maximum level similarity plus a bonus when the matching level is deeper. |
| `rarity_bonus` | Maximum level similarity plus a case-local IDF bonus for rare levels. |
| `level_agreement` | Combination of the two strongest hierarchy-level similarities. |
| `full_level_blend` | Combination of full-path and maximum-level similarities. |
| `raw_content_blend` | Combination of the original-query and stopword-filtered-query level scores. |
| `facet_bonus` | Maximum-level score plus a bonus for an explicitly requested 5W facet. |
| `multi_tag_support` | Maximum-level score plus support from multiple matching tags on the note. |
| `generic_corroboration` | Penalize a broad shallow match unless another tag, lexical, or body signal corroborates it. |
| `all_signals` | Predeclared combination of full path, two strongest levels, depth, rarity, multi-tag support, lexical tag overlap, body IDF, and whole-body embedding similarity. |
| `tier_full_first` | Full-path pass > multiple matching levels > specific single level > broad single level > body-only recovery. |
| `tier_body_before_single` | Full path and multiple levels first, then specific level, body evidence, and broad single level. |
| `tier_corroborated` | Full path > level plus lexical/body corroboration > multiple levels > specific level > broad level > body only. |
| `tier_full20/25/30_first` | The full-path-first tiers with stricter 0.20, 0.25, or 0.30 entry gates. |
| `tier_full25_body_before_single` | A 0.25 full-path gate with body evidence above an isolated broad level. |
| `tier_full25_corroborated` | A 0.25 full-path gate followed by corroborated, multi-level, specific, broad, and body-only tiers. |
| `tier_full20/25/30_all_signals` | Preserve the absolute tier order, then use `all_signals` only to order notes within a tier. |

## Fair comparison metric

Raw cosine thresholds are not directly comparable because different scoring
rules have different numeric calibration. The primary comparison is therefore
an **every-gold coverage versus retained-note curve**:

1. score and order all notes without labels;
2. retain the first 5%, 10%, 20%, ..., 100%;
3. measure the fraction of queries for which every annotated gold note is
   present; and
4. compute the area under that curve.

Higher curve area is better. The report also measures the rank of the last
gold note and the tie-aware fraction required to retain it. The tie-aware
measure includes every note tied with the lowest-scoring gold note, avoiding
credit from arbitrary filename ordering.

Development selection maximizes the macro every-gold curve area across
LoCoMo, oracle, and S-Cleaned. Mean tie-aware required fraction is the
tie-breaker. ATANT remains a separate answer-marker diagnostic.

## Exact-evidence evaluation

The table macro-averages LoCoMo, LongMemEval oracle, and S-Cleaned. `Required`
is the mean tie-aware fraction needed to contain the last gold note. `E@x%`
is every-gold coverage when retaining that percentage of notes.

| Strategy | Curve AUC | Required | E@20% | E@50% | E@80% | E@90% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **0.25 full-path tier + all signals within tier** | **0.8762** | **15.81%** | **80.33%** | 92.65% | **99.68%** | 99.93% |
| All signals, continuous | 0.8758 | 15.85% | 80.23% | 92.54% | **99.68%** | **99.95%** |
| 0.25 full-path corroborated tiers | 0.8674 | 17.58% | 78.45% | **92.85%** | 99.64% | 99.91% |
| Full path | 0.8665 | 17.68% | 78.25% | 92.66% | 99.62% | 99.93% |
| Full path + level maximum | 0.8580 | 18.71% | 76.40% | 91.25% | 99.56% | 99.89% |
| Agreement across levels | 0.8481 | 19.41% | 74.88% | 89.41% | 99.45% | 99.82% |
| Multiple matching tags | 0.8423 | 19.69% | 73.74% | 89.35% | 99.27% | 99.91% |
| Rare-level bonus | 0.8316 | 22.74% | 70.88% | 88.47% | 98.84% | 99.82% |
| Raw + content-only query | 0.8271 | 23.98% | 69.96% | 87.84% | 99.06% | 99.91% |
| Facet bonus | 0.8246 | 24.60% | 69.26% | 88.06% | 99.18% | 99.91% |
| Generic-match corroboration | 0.8235 | 24.69% | 69.13% | 87.60% | 99.14% | 99.89% |
| **Level maximum baseline** | **0.8234** | **24.69%** | **69.13%** | **87.60%** | **99.12%** | **99.91%** |
| Deeper-level bonus | 0.8180 | 24.06% | 68.02% | 87.15% | 99.12% | 99.93% |
| Leaf only | 0.7983 | 25.92% | 62.69% | 86.86% | 98.26% | 99.37% |

The development-selected `tier_full25_all_signals` strategy improves
evaluation curve AUC from 0.8234 to 0.8762. It reduces the mean fraction needed
to reach the last gold note from 24.69% to 15.81%, a 36.0% relative reduction.
It implements the intended semantics directly: a complete-path similarity of
at least 0.25 establishes the top tier, lower tiers cannot overtake it, and the
combined evidence score only orders notes within the same tier.

The simple depth bonus slightly lowers the mean required fraction but worsens
the full curve. A deeper component is not automatically more relevant. Full
path agreement and evidence from more than one level or channel are more
reliable than depth alone.

## Per-benchmark evaluation

| Benchmark | Strategy | Curve AUC | Mean required | Every@50% | Every@80% | Every@90% |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ATANT marker | Level maximum | 0.8115 | 35.88% | 84.27% | 99.00% | 100.00% |
| ATANT marker | Selected tiers | **0.8250** | **32.14%** | **85.11%** | 98.54% | 100.00% |
| LoCoMo | Level maximum | 0.7450 | 32.07% | 80.26% | 99.04% | 99.73% |
| LoCoMo | **Selected tiers** | **0.8692** | **12.17%** | **91.14%** | **99.31%** | **99.84%** |
| LongMemEval oracle | Level maximum | 0.7604 | 39.30% | 82.87% | 98.31% | 100.00% |
| LongMemEval oracle | **Selected tiers** | 0.7907 | **33.17%** | 86.80% | **99.72%** | 100.00% |
| LongMemEval-S-cleaned | Level maximum | 0.9649 | 2.71% | 99.69% | 100.00% | 100.00% |
| LongMemEval-S-cleaned | **Selected tiers** | **0.9686** | **2.08%** | **100.00%** | 100.00% | 100.00% |

The pure 0.25 full-path corroborated tier is the oracle winner, with AUC
0.8034 versus 0.7907 for the selected tier-plus-combined strategy. The
development-selected strategy still beats the level-max baseline on all four
evaluation conditions and produces the largest improvement on LoCoMo. The
continuous `all_signals` score remains slightly better on ATANT, which was not
part of exact-evidence strategy selection.

For LoCoMo, the median last-gold rank falls from 116 with level maximum to 12
with the selected tiers. Its mean tie-aware required fraction falls from
32.07% to 12.17%. A rare worst case still requires almost the complete case,
so one fixed aggressive cutoff cannot guarantee 100% every-gold coverage.

## Interpretation

The user's proposed tiered filtering prior is useful. A 0.15 full-path gate was
too permissive: most notes entered its top tier and the result collapsed to
ordinary full-path sorting. Gates from 0.20 through 0.30 produced meaningful
tiers; 0.25 combined with within-tier evidence was selected on development and
also produced the best exact-benchmark macro curve on evaluation.

Matched component depth should remain one small signal rather than the rule.
The stronger evidence is:

- the complete path agrees with the question;
- two hierarchy levels agree rather than only one generic component;
- several tags on the same note support the query;
- a tag match is corroborated by rare lexical terms or note-body similarity;
  and
- the matching level is specific within the current case.

This is a scoring experiment over all notes. It does not yet replace the
current candidate ceiling or claim final answer accuracy. The next step is to
wire `tier_full25_all_signals` into Experiment 5 as the initial filter prior
and compare it inside both frozen candidate pools:

1. current compact filter; and
2. top-96 completeness filter.

That test should report the same every-gold curves, last-gold ranks, packed
token coverage, and downstream answer accuracy. The completeness pool can
retain the broad recall ceiling while the graded prior places broad matches
such as `what: john` below longer, corroborated matches.

## Remaining filtering extensions

This sweep covers the current label-free rules that reuse the existing
MiniLM representation: complete-path agreement, independent-level agreement,
leaf and matched-level depth, tag rarity, 5W facet compatibility, multiple-tag
support, lexical corroboration, IDF-weighted body evidence, whole-note dense
evidence, hard tiers, and combined ordering within tiers.

The following changes alter the representation or add new extracted fields,
so they should remain separately identifiable rather than being folded into
the 24-rule comparison:

- compare a retrieval-trained E5 or BGE encoder with MiniLM, including latency
  and cache-size measurements;
- extract query entities, dates, and relation phrases deterministically and
  compare them with the corresponding tag levels;
- test conditional recovery only for queries whose top tier is empty or has
  weak separation from the next tier; and
- freeze the tier thresholds on development, then confirm them on held-out
  queries and the second ingestion model.

The candidate-pool and tier cross-product is now complete for both ingestion
models in
[`tier_filter_matrix.md`](tier_filter_matrix.md). The exhaustive result keeps
the combined within-tier score. Final joint selection freezes a shared 0.25
full-path-first gate and dense top-96 candidate policy for both ingestion
models; see [`joint_filter_selection.md`](joint_filter_selection.md). Qwen
retains every held-out exact gold note. Gemma misses two LoCoMo queries, which
the shared conservative recovery operating point restores at a measurable
candidate-cost increase; see
[`filter_recovery_audit.md`](filter_recovery_audit.md).
