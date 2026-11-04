# Compact filtering sweep

## Question

Can TagGraph remove more non-gold notes before ranking while retaining **every
annotated gold note**? Candidate construction is label-free. Gold labels are
used only after filtering for measurement and development selection.

This is a follow-up diagnostic for Experiments 2 and 3. It operates on
individual notes and uses the Qwen3-small `relation_hierarchy_v1` corpus.
S-Cleaned includes the 499 locally complete cases; incomplete cases are
excluded before percentages are calculated.

## Run

```bash
.venv/bin/python -m \
  src.evaluations.tag_graph.retrieval.experiments.filter_compactness_sweep \
  --focused-recovery \
  --corpus-root data/four_pass_ingestion/relation_hierarchy_v1 \
  --output-dir \
  artifacts/evaluation_results/reviewer_full/qwen3-small/filter_compactness_sweep
```

The runner writes `per_query.csv`, `summary.csv`,
`development_selection.csv`, `selected.json`, and `run.json`. The canonical
run took 329.6 seconds after its embedding caches had been built.

MiniLM is loaded from `data/model_cache/huggingface`. Tag and
whole-note vectors are cached as content-addressed NPZ shards beneath
`data/model_cache/tag_embeddings/sentence-transformers--all-MiniLM-L6-v2`.
The body cache is split by corpus chunks and is reusable across cutoff sweeps.

## Conditions

The current filter unions all lexical tag matches with every tag whose best
independent hierarchy level has MiniLM cosine similarity at least 0.15. It
adds inferred 5W-facet notes only when both lexical tag and one-term body
channels are empty.

The sweep tests:

- complete-path similarity instead of the best independent level;
- specificity weighting that downweights hierarchy components shared by many
  notes;
- within-facet competition and explicit query-facet restriction;
- all positive lexical tag matches;
- stopword-filtered, morphologically normalized IDF body coverage;
- whole-note MiniLM similarity;
- body overlap requiring one, two, or three query terms; and
- fringe recovery, which ranks only body-matching notes omitted by the current
  filter and adds the top 1 through 128.

The strict development gate rejects a condition if it loses even one query
whose complete gold set survives the current filter. Among conditions that
also meet the current every-gold percentage on each exact-evidence benchmark,
it minimizes the macro retained-note fraction. ATANT is reported separately
because its answer strings are marker evidence rather than exact note labels.

## Exact-evidence evaluation result

The table reports evaluation queries only. `Every` means that every annotated
gold note survives. `Kept` is the mean percentage of all notes retained.

| Condition | LoCoMo Every | LoCoMo Kept | Oracle Every | Oracle Kept | S-Cleaned Every | S-Cleaned Kept |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Current filter | 99.68% | 83.90% | 100.00% | 97.57% | 100.00% | 68.32% |
| Specificity, threshold 0.15 | 99.09% | 77.01% | 99.44% | 93.32% | 99.69% | 37.64% |
| Specificity + all lexical tags | 99.20% | 77.87% | 99.72% | 94.29% | **100.00%** | 47.53% |
| Full path + all lexical tags | 99.20% | 78.13% | **100.00%** | 94.69% | 99.69% | 48.66% |
| Current + two-term body overlap | 99.84% | 84.48% | **100.00%** | 97.78% | **100.00%** | 70.65% |
| Current + dense top-96 body fringe | **100.00%** | 93.27% | **100.00%** | 98.20% | **100.00%** | 71.73% |
| Current + all one-term body matches | **100.00%** | 93.50% | **100.00%** | 98.69% | **100.00%** | 77.76% |

Mean note counts for the dense top-96 completeness point are 571.7 for
LoCoMo, 10.8 for oracle, and 178.1 for S-Cleaned. It is the smallest tested
cutoff with observed 100% every-gold retention on all three exact-evidence
benchmarks. Top 64 reaches 99.95% on LoCoMo; smaller cutoffs plateau below
100% because two multi-gold queries have a required note deep in the body-only
fringe.

## Development selection did not generalize

The strict development rule selected
`adaptive_specificity_t20_idf_dense_top4_conf45`. It retained every gold note
for every evaluable development query in the three exact-evidence benchmarks
and reduced the development macro retained fraction to 63.98%.

On evaluation queries it reached only 98.40% every-gold on LoCoMo, 99.72% on
oracle, and 99.69% on S-Cleaned. It is therefore **rejected as the default
filter**. LoCoMo has only 105 evaluable development queries versus 1,874
evaluation queries in the current case-level split, and its development slice
did not expose the relevant failure modes.

The 100% top-96 result was identified after examining the evaluation sweep. It
is an observed completeness diagnostic, not a clean untouched-test selection.
Before using it as a paper headline, freeze it and confirm it with a revised
case-balanced development protocol or a fresh held-out partition.

## ATANT marker diagnostic

On 1,303 evaluation queries, the current filter retains every strict
answer-marker note for 99.31% and at least one for 99.92%. Dense top-96 fringe
recovery raises these to 99.39% and 100.00%, while changing mean retention from
83.50% to 83.94%. These are answer-marker diagnostics and are not combined
with the exact-note table.

## Interpretation

Specificity and full-path scoring remove many S-Cleaned notes, but the same
rules discard required notes in LoCoMo and oracle. Lexical recovery repairs
S-Cleaned or oracle depending on the base representation, but no compact
uniform condition preserves the current filter across all three benchmarks.

The current oversized pools are mainly caused by the low 0.15 level-max gate:
one broad hierarchy component or repeated entity is enough to admit a note.
Facet competition removes many of those notes but also removes evidence. The
remaining LoCoMo completeness misses are not high-ranking body matches; exact
100% recovery requires going as deep as 96 omitted body candidates.

For an all-gold-first pipeline, keep two explicit operating points:

1. **Frozen current filter:** lower cost, with 99.68% LoCoMo every-gold and
   100% on both LongMemEval variants.
2. **Completeness diagnostic:** current filter plus dense top-96 body fringe,
   with observed 100% every-gold and substantially larger LoCoMo pools.

Filtering alone cannot produce both compact LoCoMo pools and observed 100%
all-gold retention in this sweep. Ranking and context packing still need to
concentrate the required notes after the completeness filter.

The follow-up [`filter_signal_audit.md`](filter_signal_audit.md) attributes
the excess notes to individual filter channels and reports exact
counterfactual gold losses when each channel, dense facet, or similarity range
is removed.
