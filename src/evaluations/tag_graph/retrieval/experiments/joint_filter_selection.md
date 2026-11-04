# Joint model-agnostic filter selection

## Question

Can TagGraph freeze one filtering and tier-scoring configuration for notes
ingested by either Qwen3-small or Gemma, instead of tuning retrieval to the
ingestion model?

This is a label-safe post-processing analysis of the two completed exhaustive
tier-filter matrices. It intersects the 20,223 configurations available for
both corpora and selects on development rows only. The objective first
protects the worse ingestion model's every-gold candidate retention, then its
every-gold coverage-curve AUC, and only then efficiency. Held-out rows are read
after the shared configuration is frozen.

## Run

First complete `tier_filter_matrix.py --pool-set exhaustive` for both ingestion
models. Then run:

```bash
.venv/bin/python -m \
  src.evaluations.tag_graph.retrieval.experiments.joint_filter_selection
```

Outputs are written to
`artifacts/evaluation_results/reviewer_full/joint_filter_selection/`.

## Frozen shared configuration

- Candidate pool: level-max dense tags at 0.15, all positive lexical tag
  matches, zero-evidence 5W fallback, and the top 96 dense note-body matches
  from the remaining one-word lexical-overlap fringe.
- Tier gate: 0.25.
- Tier order: full-path match, multi-level match, specific isolated level,
  broad isolated level, body evidence, unmatched.
- Within-tier score: the same combined tag, full-path, lexical, IDF-body,
  dense-body, specificity, and support score for both corpora.

The corresponding implementation constants and candidate builders live in
`src/methods/tag_graph/retrieval/graded_filtering.py` and
`src/methods/tag_graph/retrieval/compact_filtering.py`.

On joint development data, this policy has 100% every-gold candidate survival
for both ingestion models. Its worse-model coverage-curve AUC is 0.8735 and
its mean across models is 0.8744. The worse-model mean tie-aware fraction to
the last gold note is 16.43%. Full-path-first and body-before-single were tied;
full-path-first is frozen because it directly expresses the intended hierarchy
priority.

The shared 0.25 tier gate is more robust than using Gemma's independently
selected 0.20 gate: 0.25 has the better worse-model development AUC (0.8735
versus 0.8725), even though 0.20 has a slightly larger two-model mean.

## Held-out exact-evidence result

Macro values give equal weight to LoCoMo, LongMemEval oracle, and
LongMemEval-S-cleaned.

| Ingestion model | Queries | Macro pool every-gold | Macro gold recall | Macro notes retained | Curve AUC | Fraction to last gold |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-small | 2,549 | **100.000%** | **100.000%** | 87.73% | 0.8759 | 15.84% |
| Gemma | 2,543 | 99.964% | 99.992% | **84.22%** | **0.8853** | **14.78%** |

| Ingestion model | Benchmark | Queries | Pool every-gold | Notes retained |
| --- | --- | ---: | ---: | ---: |
| Qwen3-small | LoCoMo | 1,874 | 100.000% | 93.27% |
| Qwen3-small | LongMemEval oracle | 356 | 100.000% | 98.20% |
| Qwen3-small | LongMemEval-S-cleaned | 319 | 100.000% | 71.73% |
| Gemma | LoCoMo | 1,874 | 99.893% | 88.74% |
| Gemma | LongMemEval oracle | 356 | 100.000% | 97.92% |
| Gemma | LongMemEval-S-cleaned | 313 | 100.000% | 66.00% |

The only standard-pool omissions are two Gemma LoCoMo queries. The separate
[`filter_recovery_audit.md`](filter_recovery_audit.md) investigates them.

## Decision

Use this single standard policy for Experiment 5 across both ingestion
models. Keep an all-notes result as the strict recall ceiling, not as a
Gemma-specific production setting. This preserves a clean method claim: the
algorithm, thresholds, candidate budget, tier order, and signal weights do not
depend on which model generated the notes.
