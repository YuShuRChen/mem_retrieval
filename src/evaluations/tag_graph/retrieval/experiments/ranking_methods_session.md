# Experiment 6A–6C: completed session-level graph ranking methods

Report date: 2026-10-10

**Historical runner:** `ranking_methods_session.py`

**Status:** The deterministic graph, ablation, fusion, and native-retrieval
comparison is complete on the frozen `relation_hierarchy_v1` Qwen3-small
corpora for ATANT, LoCoMo, and LongMemEval oracle. Model-based embedding and
cross-encoder conditions were not run because this project environment does
not contain a pinned model, revision, tokenizer, or inference runtime.

**Superseded baseline notice:** This phase ranks synthetic source sessions and
predates the canonical note-level Experiment 5 result in `ranking.md`. Its
graph ablations remain historical diagnostics, but its selected baseline and
headline comparison must not be combined with the new note-level metrics.
Experiment 6 requires a note-level rerun against
`combined_neural50_hybrid_50` before it can select a graph contribution.

## Research question

Can a complete graph ranking method improve on the interpretable score chosen
in Experiment 5?

This experiment answers the question in two ways:

1. **Fixed candidates:** Every ranker receives exactly the same Experiment 3
   candidates. Any difference comes from ordering.
2. **Native end to end:** Each graph method uses the candidates it reaches on
   its own. This measures candidate discovery and ordering together.

ATANT uses notes as retrieval units. LoCoMo and LongMemEval use source
sessions. When a session contains several notes, a graph method's session
score is the maximum score of its notes. This avoids favoring a session merely
because it contains more notes.

## Terminology correction

The code inspection found that `AdaptiveGraphRetriever` and the existing
`taggraph_diffusion` benchmark condition are aliases for the same adaptive
random-walk implementation in
`src/methods/tag_graph/retrieval/strategies/adaptive.py`. They are evaluated
once as `adaptive_diffusion`; reporting them as independent methods would
duplicate one result.

The modes named `no_recency`, `no_siblings`, `token_idf_match`,
`complete_tag_idf`, `max_per_branch`, and `full_specificity` belong to the
localized TagGraph ranker. They are reported as localized-ranker ablations,
not adaptive-random-walk ablations.

## Methods tested

### Interpretable baselines

- BM25 body-text ranking.
- The earlier Experiment 5A weighted score.
- The development-selected Experiment 5 structured score.

### Complete graph rankers

- Localized TagGraph without TF-IDF.
- Localized TagGraph with TF-IDF.
- Localized ablations for recency, sibling relations, token IDF, complete-tag
  IDF, maximum contribution per branch, and full specificity.
- Adaptive random walk, also exposed by the existing adaptive-graph and graph
  diffusion aliases.

### Fusion

- Add 25% or 50% of a max-normalized localized or adaptive graph score to the
  Experiment 5 score.
- Reciprocal-rank fusion between the Experiment 5 ranking and a graph ranking.

The complete experiment evaluates 21 fixed-candidate rankers and nine native
graph configurations. Method selection uses macro development MRR@5 across
the three benchmarks. The held-out evaluation split is inspected only after
the selection rule is applied.

## How to run it

From the repository root:

```bash
.venv/bin/python -m \
  src.evaluations.tag_graph.retrieval.experiments.ranking_methods_session \
  --benchmark atant --benchmark locomo --benchmark longmemeval \
  --corpus-version relation_hierarchy_v1 \
  --output-dir \
  artifacts/evaluation_results/relation_hierarchy_v1/experiments/ranking_methods
```

Add `--smoke` for one case and at most five queries per benchmark condition.

The output directory contains `summary.csv`, `summary.md`,
`development_macro.csv`, `conditions.csv`, `per_query.csv`, `diagnostics.csv`,
and `run.json`. The run manifest records code and corpus hashes, method aliases,
and the reason model-based methods were excluded.

## Development selection

| Fixed-candidate method | Macro development MRR@5 |
| --- | ---: |
| **Experiment 5 structured score** | **0.9116** |
| Experiment 5 + 25% adaptive random walk | 0.9080 |
| Experiment 5 + 25% localized TF-IDF | 0.9064 |
| Experiment 5 + 25% localized full specificity | 0.9032 |
| Earlier Experiment 5A score | 0.8984 |
| Adaptive random walk | 0.8497 |

The Experiment 5 score remains the selected benchmark-agnostic ranker.

## Fixed-candidate held-out results

### Main comparison

| Method | ATANT MRR@5 | LoCoMo MRR@5 | LongMemEval MRR@5 | Macro MRR@5 |
| --- | ---: | ---: | ---: | ---: |
| **Experiment 5 structured score** | **0.9025** | 0.7928 | 1.0000 | 0.8984 |
| Experiment 5 + 25% adaptive random walk | 0.8936 | **0.8050** | 1.0000 | **0.8995** |
| Experiment 5 + 25% localized TF-IDF | 0.9045 | 0.7704 | 1.0000 | 0.8916 |
| Experiment 5 + 25% localized full specificity | 0.9039 | 0.7701 | 1.0000 | 0.8913 |
| Earlier Experiment 5A score | 0.9016 | 0.7473 | 1.0000 | 0.8830 |
| BM25 | 0.8757 | 0.7134 | 1.0000 | 0.8630 |
| Adaptive random walk | 0.8431 | 0.6952 | 1.0000 | 0.8461 |
| Localized full specificity | 0.8803 | 0.5672 | 1.0000 | 0.8159 |
| Localized TF-IDF | 0.8624 | 0.4199 | 1.0000 | 0.7608 |
| Localized baseline | 0.8427 | 0.3768 | 1.0000 | 0.7398 |

The 25% adaptive fusion has the highest descriptive held-out macro value, but
it was not selected on development. It improves LoCoMo and harms ATANT:

| Benchmark | Experiment 5 | +25% adaptive | Change |
| --- | ---: | ---: | ---: |
| ATANT | 0.9025 | 0.8936 | -0.0090 |
| LoCoMo | 0.7928 | 0.8050 | +0.0122 |
| LongMemEval oracle | 1.0000 | 1.0000 | 0.0000 |

On held-out LoCoMo queries, the fusion improves first-gold rank for 87 queries
and worsens it for 57. On ATANT, it improves 24 and worsens 42. This tradeoff
also appears on development: LoCoMo improves from 0.8283 to 0.8309 while
ATANT falls from 0.9066 to 0.8931. The frozen selection therefore remains the
Experiment 5 score.

### Localized TagGraph ablations

| Localized configuration | ATANT MRR@5 | LoCoMo MRR@5 | Macro MRR@5 |
| --- | ---: | ---: | ---: |
| Baseline | 0.8427 | 0.3768 | 0.7398 |
| No recency | 0.8585 | 0.3819 | 0.7468 |
| No siblings | 0.8446 | 0.4900 | 0.7782 |
| Token IDF | 0.8711 | 0.5247 | 0.7986 |
| Token and complete-tag IDF | 0.8716 | 0.5378 | 0.8031 |
| Maximum contribution per branch | 0.8738 | 0.5561 | 0.8100 |
| **Full specificity** | **0.8803** | **0.5672** | **0.8159** |

The specificity changes consistently improve the localized ranker. Removing
sibling propagation produces a large LoCoMo gain, and the IDF and branch
controls improve it further. Even the complete full-specificity configuration
remains well below the Experiment 5 score.

## Native end-to-end results

These rows allow each graph method to choose its own candidates.

| Method | Benchmark | Any gold survives | Mean candidates | MRR@5 |
| --- | --- | ---: | ---: | ---: |
| Adaptive random walk | ATANT | 100.00% | 6.21 | 0.7772 |
| Adaptive random walk | LoCoMo | 100.00% | 25.61 | 0.6952 |
| Adaptive random walk | LongMemEval oracle | 100.00% | 1.85 | 1.0000 |
| Localized TF-IDF | ATANT | 94.79% | 3.49 | 0.8244 |
| Localized TF-IDF | LoCoMo | 100.00% | 25.61 | 0.4199 |
| Localized TF-IDF | LongMemEval oracle | 100.00% | 1.85 | 1.0000 |
| Localized full specificity | ATANT | 73.81% | 1.27 | 0.6933 |
| Localized full specificity | LoCoMo | 85.78% | 7.30 | 0.5647 |
| Localized full specificity | LongMemEval oracle | 97.08% | 1.59 | 0.9708 |

Adaptive native retrieval reaches every gold item but is effectively an
all-session search on LoCoMo. Its mean of 25.61 candidates is slightly larger
than the Experiment 3 filter's 25.52. Its ATANT candidate set is also much
larger, increasing from 2.44 fixed candidates to 6.21 native candidates while
reducing MRR.

Full specificity produces much smaller native candidate sets, but its losses
are too large for it to act as a standalone filter. Its LoCoMo any-gold ceiling
is only 85.78%.

## Runtime

Mean held-out LoCoMo ranking time per query:

| Method | Seconds per query |
| --- | ---: |
| Experiment 5 structured score | 0.056 |
| Localized baseline | 0.077 |
| Localized full specificity | 0.102 |
| Adaptive random walk | 0.150 |
| Experiment 5 + adaptive random walk | 0.206 |

The current adaptive implementation reconstructs corpus statistics and a
transition graph for every query, then runs 20 propagation steps. Caching the
case-level structures could reduce its runtime, but that optimization would
not change the ranking result measured here.

## Interpretation

The deterministic graph methods do not replace the Experiment 5 scorer. The
localized specificity ablations improve their own baseline substantially, but
the final graph-only score remains weak on LoCoMo. Adaptive random walk is the
strongest graph-only method and contributes useful information to some LoCoMo
queries, yet the same fusion hurts ATANT and loses on the development macro
selection rule.

The useful Experiment 6 result is therefore narrower than selecting a new
ranker: adaptive graph evidence is complementary for some long, many-session
histories. Experiment 8 should test whether a query-level gate can identify
those histories without using benchmark identity or held-out labels.

## Model-based methods

No embedding, cross-encoder, or small-LLM ranker was executed. The active
environment lacks the necessary runtime packages and a pinned ranking model.
Adding an arbitrary downloaded model after inspecting these results would make
the experiment harder to reproduce. A model-based extension should first pin
the model name, exact revision, tokenizer, input format, precision, and
inference settings, then use the same case-grouped development selection and
held-out protocol.

## Decision for the next stage

Keep the Experiment 5 structured score as the benchmark-agnostic ranker. Carry
the 25% adaptive fusion into later robustness analysis as a secondary
condition because of its LoCoMo gain. In Experiment 7, combine the selected
ranker with smaller filters, optional hierarchy expansion, and adaptive native
retrieval to measure filtering and ranking together.
