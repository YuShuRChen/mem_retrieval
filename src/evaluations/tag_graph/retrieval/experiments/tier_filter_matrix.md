# Tiered filtering matrix

## Question

Which candidate-generation configuration and which hierarchy-tier definition
put every required note as early as possible?

This follow-up crosses the filtering choices from Experiments 2--4 rather
than evaluating one tier rule over all notes. Gold annotations are absent from
candidate generation and scoring. They are used only for development
selection and held-out measurement.

## Matrix

Each exhaustive model run contains **321 candidate pools** and **63 scoring
rules**, for **20,223 combinations per query**.

Candidate pools cover:

- the answerability-first full-path and completeness-first level-max tag
  filters from Experiment 2;
- lexical tags, dense tags, body overlap, unions, intersections, adaptive body
  fallback, and gated or unconditional 5W recovery from Experiment 3;
- all parent, sibling, descendant, capped-subtree, and conditionally applied
  graph expansions from Experiment 4;
- the compact-filter threshold, specificity, facet-margin, lexical, IDF-body,
  dense-body, and recovery grids; and
- an all-notes ceiling.

The systematic tier grid crosses:

- full-path entry gates of 0.15, 0.20, 0.25, 0.30, and 0.35;
- three absolute tier orders: full-path first, body before a broad isolated
  tag, and tag/body corroboration before other tag matches; and
- four within-tier scores: the tier's native evidence, maximum tag-level
  similarity, full-path similarity, and the combined tag/lexical/body score.

The three untiered controls are maximum tag-level similarity, full-path
similarity, and the continuous combined score.

## Run

```bash
.venv/bin/python -m \
  src.evaluations.tag_graph.retrieval.experiments.tier_filter_matrix \
  --ingestion-model qwen3-small \
  --corpus-root data/four_pass_ingestion/relation_hierarchy_v1 \
  --pool-set exhaustive \
  --output-dir \
  artifacts/evaluation_results/reviewer_full/qwen3-small/tier_filter_matrix_exhaustive
```

The Qwen3-small run evaluated all five ATANT splits, all ten LoCoMo cases, 500
LongMemEval oracle cases, and the 499 completed S-Cleaned cases. It took
1,519.2 seconds with cached MiniLM weights and embeddings. The equivalent
Gemma command changes `--ingestion-model` and the output directory to `gemma`.
It evaluated 487 completed S-Cleaned cases and took 2,629.6 seconds.

## Qwen3-small development selection

The efficiency-first selection is:

- candidate pool: dense full-path tag matching at 0.15;
- full-path tier gate: 0.25;
- tier order: full path, multiple tag levels, specific isolated level, body
  evidence, broad isolated level, then unmatched notes; and
- within-tier order: the combined tag, lexical, IDF-body, and whole-note
  embedding score.

Putting body evidence before a broad isolated level tied with putting the
broad level first. The current data therefore selects the 0.25 gate and the
combined within-tier score, but does not establish which of those two lower
tier orders is superior.

The tag-only candidate pool and several equivalent no-op adaptive or graph
conditions tie. The compact `full_path_t15` name is retained as the canonical
selection because it describes the actual candidate rule directly.

| Development configuration | Curve AUC | Mean fraction to last gold | Pool every-gold | Notes retained |
| --- | ---: | ---: | ---: | ---: |
| **Full-path-0.15 pool + 0.25 tiers + combined within-tier** | **0.8736** | **16.43%** | **100.00%** | **71.81%** |
| All notes + same tier score | 0.8735 | 16.43% | 100.00% | 100.00% |
| Dense top-96 completeness pool + same tier score | 0.8735 | 16.43% | 100.00% | 89.25% |
| Dense top-96 + continuous combined score | 0.8721 | 16.56% | 100.00% | 89.25% |
| Dense top-96 + full path only | 0.8657 | 17.84% | 100.00% | 89.25% |
| Dense top-96 + level maximum only | 0.8207 | 26.06% | 100.00% | 89.25% |

Body, 5W, and graph expansion do not improve development AUC over the
tag-only pool. Their useful role is recovery: they can restore notes that a
more aggressive tag cutoff excludes.

## Held-out exact-evidence evaluation

The efficiency-selected full-path pool misses some held-out evidence. Because
the project prioritizes every-gold retention, the report also freezes the
previously declared dense top-96 body-fringe pool and selects only its tier
score on development.

| Track | Curve AUC | Mean fraction to last gold | Pool every-gold | Notes retained | Every@20% | Every@50% | Every@80% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Efficiency: full-path-0.15 | 0.8731 | 16.11% | 99.39% | 70.04% | 80.13% | 92.44% | 99.15% |
| **Completeness: dense top-96** | **0.8759** | **15.84%** | **100.00%** | **87.73%** | **80.13%** | **92.65%** | **99.62%** |
| All-notes ceiling | 0.8759 | 15.84% | 100.00% | 100.00% | 80.13% | 92.65% | 99.62% |

The completeness pool exactly matches the all-notes ceiling at the reported
coverage points while removing 12.27% of notes. It retains every held-out gold
note on LoCoMo, LongMemEval oracle, and S-Cleaned. ATANT remains a separate
answer-marker diagnostic: its every-marker retention is 99.39% with the
completeness pool and 96.62% with the efficiency pool.

### Completeness track by benchmark

| Benchmark | Queries | Pool every-gold | Notes retained | Mean fraction to last gold | Curve AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| LoCoMo | 1,874 | 100.00% | 93.27% | 12.19% | 0.8693 |
| LongMemEval oracle | 356 | 100.00% | 98.20% | 33.24% | 0.7899 |
| LongMemEval-S-cleaned | 319 | 100.00% | 71.73% | 2.08% | 0.9686 |

## Gemma result

Gemma was selected independently. It does not choose the Qwen threshold or
candidate filter:

- efficiency pool: specificity-weighted tags at 0.15;
- full-path tier gate: 0.20;
- tier order: full path, multiple levels, specific level, body evidence, then
  a broad isolated level; and
- within-tier order: the same combined tag, lexical, IDF-body, and whole-note
  embedding score selected for Qwen.

| Gemma track | Curve AUC | Mean fraction to last gold | Pool every-gold | Notes retained | Every@20% | Every@50% | Every@80% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Efficiency: specificity-0.15 | 0.8831 | 14.98% | 99.48% | 64.08% | 82.29% | 94.66% | 99.39% |
| Dense top-96 recovery | 0.8842 | 14.87% | 99.96% | 84.22% | 82.29% | 94.68% | 99.68% |
| **Strict completeness: all notes** | **0.8842** | **14.87%** | **100.00%** | 100.00% | **82.29%** | **94.68%** | **99.68%** |

The Gemma top-96 pool misses the final gold note for two held-out LoCoMo
queries. LongMemEval oracle and S-Cleaned remain at 100% pool every-gold
coverage. None of the other 320 candidate configurations reaches 100% across
all three exact-evidence benchmarks while removing any notes, so strict Gemma
completeness currently requires the all-notes ceiling.

Across both ingestion models, the stable finding is the combined within-tier
score. The best full-path gate is model-dependent: 0.25 for Qwen and 0.20 for
Gemma. The order of body-only versus broad isolated-tag notes remains tied
with the corresponding full-path-first rule on development for both models.

## Conclusion

### Final joint-policy follow-up

The independent selections below are useful diagnostics, but they are not the
final method configuration. Joint development selection across all 20,223
shared configurations freezes one model-agnostic policy: dense top-96
body-fringe candidates, a 0.25 full-path-first tier gate, and the combined
within-tier score. See
[`joint_filter_selection.md`](joint_filter_selection.md). The shared policy
retains every held-out exact gold note for Qwen and 99.964% on a benchmark
macro average for Gemma; its only omissions are two LoCoMo queries examined in
[`filter_recovery_audit.md`](filter_recovery_audit.md).

The exhaustive grids do not change the tier conclusion. Both models favor an
absolute full-path tier followed by the combined tag, lexical, and body score
within each tier. Independent optimization produces different gates, but the
joint robustness objective selects the shared 0.25 gate. The independently
selected Qwen and Gemma settings remain ablations showing the cost of allowing
model-specific tuning.

The tier score and candidate pool serve different purposes. A broad recovery
pool protects recall; the tiers prevent its extra notes from displacing strong
full-path and multi-level matches. Body, 5W, and graph expansion are not
selected as unconditional filters because they add candidates without
improving the development curve. They remain useful as bounded recovery
sources.

Use the same dense top-96 pool and 0.25 full-path-first tier score as
Experiment 5's primary input for both corpora. Carry the conservative recovery
and all-notes pools as shared recall ceilings rather than Gemma-specific
exceptions. This experiment stops before final answer generation; Experiment
5 must determine whether the larger contexts improve answer accuracy.
