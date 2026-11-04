# Retrieval experiment catalog

## Status and scope

This document is the working catalog for retrieval experiments on the
`main` four-pass-v6 Qwen3-small and Gemma corpora. Each ingestion model is
an independent experimental condition. It treats each experimental question
as an equal candidate for investigation. The current paper draft is useful
background, but it does not determine which experiments receive the most
attention or how the eventual paper is organized.

The modules under `experiments/` belong specifically to TagGraph. Generic
benchmark contracts, metrics, and runners remain under `src/evaluations/evaluation/`,
while production retrieval remains under `src/methods/tag_graph/retrieval/`.
Except where a section is marked implemented, the command examples describe
intended interfaces only. Running an empty placeholder does not run an experiment.

Every implemented experiment has one public runnable `.py` file and one
same-name `.md` file in `experiments/`. The Markdown file defines the question,
documents the exact command, reports the headline tables, and interprets the
result. Additional Python modules may implement internal sweeps, but they are
not the public experiment entry point.

Reusable query normalization, feature construction, tag matching, and
candidate generation belong in `src/methods/tag_graph/retrieval/`. Experiment
modules may choose configurations and budgets, but they should not implement
retrieval algorithms or expose gold annotations to those algorithms.

The current benchmark set for both ingestion models is:

- ATANT, including its core and stress splits;
- LoCoMo; and
- LongMemEval oracle; and
- LongMemEval-S-cleaned, restricted to complete cases for each corpus
  condition. The current local Qwen3-small corpus has 500 complete cases. Case
  `505af2f5` has one audited synthetic no-response interaction that is
  intentionally note-ineligible; the earlier 499-case count incorrectly
  treated that valid `success_empty` result as an incomplete note. The
  published Experiments 1–4 snapshot used 490 complete cases. The latest
  completed Gemma result has 487 complete cases.

Partial LongMemEval-S-cleaned case directories are excluded before split
assignment and percentage calculation. Percentages therefore use the complete
case count recorded by each run. The exact included
and excluded case IDs for each model must be pinned in
[`reproducibility/taggraph_retrieval_v1.json`](../../../../reproducibility/taggraph_retrieval_v1.json).
GPT-OSS currently has only 44 completed S-cleaned cases and is excluded from
the primary comparison; it may be reported as an explicitly incomplete
diagnostic.
The current LongMemEval corpora use `role_aware_messages_v2`. The adapter reads
the recorded role, ignores empty placeholders, retains unmatched nonempty
messages, and assigns message-based identities. The historical
`reserved_slots_v1` positional-pairing caveat does not apply to these corpora.
Incomplete cases are excluded from every denominator.

LongMemEval oracle is useful for testing ordering within the supplied
evidence, but it cannot establish how
well a filter rejects distractor sessions because its input has already been
restricted to oracle evidence. LoCoMo supports session-level filtering and
ranking analysis. ATANT mainly supports note or batch ranking; its source
stories do not provide the same many-session filtering problem as LoCoMo.


### Canonical two-model run

The paper run uses the reviewer runner so the identical sweep is executed
independently for both ingestion models and outputs cannot overwrite one
another:

```bash
.venv/bin/python tools/run_retrieval_paper_experiments.py \
  --experiments 1 2 3 4 \
  --ingestion-model qwen3-small \
  --ingestion-model gemma \
  --benchmark atant --benchmark locomo \
  --benchmark longmemeval --benchmark longmemeval_s_cleaned \
  --output-root artifacts/evaluation_results/reviewer_full
```

The runner writes `qwen3-small/<experiment>/` and `gemma/<experiment>/`.
Experiments 3 and 4 additionally write `any/` and `every/` track directories.
Experiments 2–4 preserve their per-model ablations under the same stable split.
Experiment 5 consumes the frozen universal note-filter candidate exports and
selects one ranking condition jointly across ingestion models.

### Publishing completed runs

Completed paper runs are uploaded to the `evaluation-results` branch of the
same Hugging Face dataset repository. The `artifacts` branch remains reserved
for ingestion artifacts. Each uploaded run records the exact `main` corpus
commit and source-code commit; see
[`docs/evaluation_results_publication.md`](../../../../docs/evaluation_results_publication.md).

### Paper-use status

Experiments 1–4 have current two-model result artifacts. Experiment 2 includes
lexical, WordNet, dense complete-path, dense per-level, and lexical-plus-dense
filtering conditions. Experiment 3 consumes both selected Experiment 2 tracks
and independently selects a recovery policy for each model and objective.
Experiment 4 consumes both Experiment 2 tracks at note level and compares body,
gated 5W, and graph recovery. The universal standard filter freezes the same
benchmark-agnostic policy for Qwen3-small and Gemma; a separately labeled
conservative recovery reaches 100% all-gold retention but is not used for the
primary ranking result. Experiment 5's 43-condition base sweep independently
selects the same ranker for both ingestion models: 50% deterministic evidence,
50% combined tag/body MiniLM similarity, and a 30% maximum-note session prior.
Held-out exact-benchmark macro Every@12 is 86.67% for Qwen and 87.43% for
Gemma. Every held-out gold note survives the standard filter, so the remaining
gap is ranking, dominated by LoCoMo multi-gold questions. ATANT remains a
separate answer-marker diagnostic because it lacks exact source-turn labels.
Targeted auxiliary/set reranking and Experiment 6 graph ranking can now start
from this shared base.

## Qwen3-small Experiments 1–5 paper snapshot

This is the concise, paper-facing Qwen3-small result as of 2026-11-04. The
metric deliberately changes with the stage: Experiment 1 measures corpus
availability, Experiments 2–4 measure pre-ranking candidate survival and cost,
and Experiment 5 measures ranked evidence and downstream answer accuracy.
These are not five versions of the same accuracy metric.

| Experiment | Frozen Qwen3-small result | Interpretation |
| --- | --- | --- |
| 1. Source coverage | 100% indexed exact evidence and literal source-text preservation for LoCoMo, LongMemEval oracle, and all 479 positive-evidence S-Cleaned cases; all 21 S-Cleaned abstention cases remain in the 500-case corpus. ATANT reaches 100% answer-content presence after normalization and semantic review. | Ingestion is not the limiting stage for the measured labels. |
| 2. Query-to-tag filtering | On the original four-benchmark held-out selection, the completeness-first filter retains at least one gold note for 99.85–100% of queries and every gold note for 99.16–100%. The corrected full-500 S-Cleaned confirmation gives 99.79% any-gold and 99.58% every-gold while retaining 39.99% of notes; the broader level-max alternative reaches 100%/100% while retaining 65.00%. | Dense tag matching supplies a strong but explicit coverage/compactness tradeoff. |
| 3. Tag/body/5W fusion | Development selection keeps tags alone. On full-500 S-Cleaned this is 99.79% any-gold, 99.58% every-gold, and 39.99% of notes. Always-on 5W reaches 100%/100% but retains 92.30%, so it is a ceiling rather than the selected filter. | Body and 5W recover evidence, but their marginal gain is too expensive at filtering time. |
| 4. Hierarchy expansion | Development selection keeps `tags__none`. On full-500 S-Cleaned, two-hop parent-subtree expansion reaches 100%/100% only by retaining 96.33% of notes, versus 99.79%/99.58% at 39.99% with no graph expansion. | Graph expansion is a negative filtering result: broad relatives recover the final miss but nearly eliminate filtering. |
| 5. Ranking and answering | The universal standard filter makes every held-out gold note reachable. The selected ranker achieves 86.67% exact-benchmark macro Every@12 and 89.23% S-Cleaned Every@12. S-Cleaned answer accuracy is 84.62% on 325 held-out exact-evidence questions and 85.40% descriptively over all 500 questions. | The remaining loss is primarily final-gold ordering and multi-note synthesis, not corpus availability. |

Experiments 2–4 retain the original 490-complete-case S-Cleaned snapshot as
their primary cross-benchmark held-out comparison because their configurations
were frozen jointly over all four benchmarks and both ingestion models. Their
later full-500 Qwen-only S-Cleaned runs are confirmation analyses and are
labeled as such; they do not silently replace the frozen selection. Experiment
5 uses the corrected 500-case Qwen corpus and a separately frozen universal
standard filter.

On the same 324 current-corpus questions, top-12 notes, GPT-4.1-mini reader,
and official judge, Experiment 5 improves over the submission-era Stopwords
ranker from 70.68% to 89.20% every-gold retrieval and from 74.69% to 84.57%
answer accuracy. This is a paired algorithm comparison on the current corpus,
not a literal reproduction of the older submitted run.

## Experiment index

| Experiment | Status | Public runner | Report |
| --- | --- | --- | --- |
| 1. Gold-source and answer presence | Complete; final two-model result | [`source_coverage.py`](experiments/source_coverage.py) | [`source_coverage.md`](experiments/source_coverage.md) |
| 2. Query-to-tag matching | Complete; lexical, WordNet, dense, and fused two-model result | [`query_to_tag_matching.py`](experiments/query_to_tag_matching.py) | [`query_to_tag_matching.md`](experiments/query_to_tag_matching.md) |
| 3. Tag and note-text candidate fusion | Complete; final two-model result | [`tag_text_fusion.py`](experiments/tag_text_fusion.py) | [`tag_text_fusion.md`](experiments/tag_text_fusion.md) |
| 4. Hierarchy expansion | Complete; final two-model, two-track note-level result | [`hierarchy_expansion.py`](experiments/hierarchy_expansion.py) | [`hierarchy_expansion.md`](experiments/hierarchy_expansion.md) |
| 5. Ranking, complete-note context packing, and downstream answering | Shared 43-condition Qwen/Gemma base selection and held-out retrieval evaluation complete; corrected 325-query held-out and descriptive all-500 Qwen top-12 answering complete; targeted auxiliary/set reranking remains | [`ranking.py`](experiments/ranking.py), [`joint_ranking_selection.py`](experiments/joint_ranking_selection.py), [`answer_ranked.py`](experiments/answer_ranked.py) | [`ranking.md`](experiments/ranking.md), [`answer_ranked.md`](experiments/answer_ranked.md), [`exact_evidence_packing.md`](experiments/exact_evidence_packing.md) |
| 6. Graph ranking methods | Runner corrected for frozen note candidates and final-gold-rank selection; full rerun pending | [`ranking_methods.py`](experiments/ranking_methods.py) | [`ranking_methods.md`](experiments/ranking_methods.md) |
| 7. Filtering, ranking, and context packing | Deferred to follow-up paper; historical runner retained | [`filter_rank_interaction.py`](experiments/filter_rank_interaction.py) | [`filter_rank_interaction.md`](experiments/filter_rank_interaction.md) |
| 8. Chronological graph growth and adaptive feedback | Planned | `adaptive_graph_replay.py` | `adaptive_graph_replay.md` |
| 9. Robustness and generalization | Planned | [`robustness.py`](experiments/robustness.py) | `robustness.md` |
| 10. Failure and recovery analysis | Implemented | [`failure_analysis.py`](experiments/failure_analysis.py) | [`failure_analysis.md`](experiments/failure_analysis.md) |
| 11. Frozen end-to-end confirmation | Planned | Shared [`evaluate_benchmark.py`](../../evaluate_benchmark.py) runner | This document |

Filtering follow-up diagnostics preserve the numbered experiment plan:

- [`filter_compactness_sweep.md`](experiments/filter_compactness_sweep.md)
  searches for smaller note pools under an every-gold constraint.
- [`filter_signal_audit.md`](experiments/filter_signal_audit.md) attributes
  surviving gold and non-gold notes to their filter channels and measures the
  exact gold cost of removing each channel, dense facet, or similarity range.
- [`graded_filter_scoring.md`](experiments/graded_filter_scoring.md) compares
  depth, specificity, multi-level agreement, full-path, lexical, and body
  evidence as initial filter scores using every-gold coverage versus retained
  notes.
- [`tier_filter_matrix.md`](experiments/tier_filter_matrix.md) crosses the
  systematic tier grid with every filtering family from Experiments 2--4 and
  the exhaustive compact-filter grid.
- [`joint_filter_selection.md`](experiments/joint_filter_selection.md) freezes
  one candidate pool, tier gate, tier order, and within-tier score jointly for
  Qwen3-small and Gemma.
- [`filter_recovery_audit.md`](experiments/filter_recovery_audit.md) diagnoses
  the two remaining Gemma LoCoMo omissions and evaluates a shared conservative
  recovery operating point.

## Why the experiments are separate

A final retrieval score combines several decisions:

1. whether the annotated evidence exists in the source and indexed corpus;
2. how the query is normalized;
3. how query text is compared with tags;
4. whether matching tags are expanded through the hierarchy;
5. how tag and note-body candidates are combined;
6. which interpretable signals rank the surviving candidates;
7. whether the system ranks notes, sessions, or a hierarchy of both;
8. how tags, note bodies, and complete sessions are represented for semantic
   comparison;
9. whether graph evidence improves note ranking and evidence grouping in a follow-up study;
10. how filtering, ranking, and context packing interact at a fixed token
    budget; and
11. whether graph weights learned during chronological replay improve later
    retrieval and whether the frozen final system transfers those gains to
    answer accuracy.

Changing several of these at once can improve the final score without showing
which change helped. Each placeholder below isolates one question first. The
joint experiment then checks whether individually useful choices remain useful
when combined.

## Shared evaluation contract

Every implemented experiment should use the same protocol unless its section
states otherwise.

### Inputs

- Treat ingested corpora as read-only.
- Record the benchmark dataset path and hash.
- Record the corpus path, ingestion identity, extractor model, and manifest
  compatibility fields.
- Use the benchmark adapter for relevance labels and source identities.
- Use a fixed reference date when a ranking method includes recency.
- Never inspect gold evidence while creating candidates or scores.

### Split policy

- Select configurations on a development split only.
- Keep a final split uninspected until the candidate configurations and
  selection rule are frozen.
- Preserve official benchmark splits when they exist. If a benchmark lacks a
  development split, derive one deterministically from stable case IDs and
  record the seed. Keep all queries from the same memory history on one side
  of the split.
- Report any earlier-inspected split as descriptive rather than held out.

### Ingestion-model selection policy

- Run the complete candidate and weight sweep for both Qwen3-small and Gemma.
- Select one shared final configuration from the intersection of the two
  development grids. First maximize the worse model's every-gold candidate
  retention, then its every-gold coverage-curve AUC, then minimize required
  and retained fractions.
- Freeze the same candidate construction, thresholds, tier order, and weights
  for both ingestion models before reading evaluation rows. Model-specific
  winners remain ablations, not final method variants.
- Report results separately for both corpora before any mean. Never hide a
  weaker model behind the joint average.
- Save results beneath separate model directories and record the ingestion
  model in every CSV row and `run.json`.

### Filtering measurements

Measure these before truncating or ranking candidates:

- fraction of queries retaining every gold source;
- fraction retaining at least one gold source;
- mean fraction of gold sources retained;
- mean, median, and 95th-percentile candidate count;
- mean fraction of the searchable corpus removed;
- zero-candidate rate; and
- runtime per query.

Both every-gold and any-gold survival are necessary. Any-gold survival shows
whether the filter found relevant evidence at all. Every-gold survival detects
when a multi-source answer has become impossible.

For benchmarks whose natural retrieval unit is a note rather than a session,
report the same measurements at note level. When reliable source-session IDs
exist, report both levels.

### Ranking measurements

Every ranking metric must name its retrieval unit. A session MRR measures
session selection; it must not be presented as the rank of the notes sent to
an answer model. At minimum, report:

- session MRR and Hit when the experiment ranks sessions;
- exact-source note MRR;
- note Hit at 1, 3, 5, 10, and 20;
- mean gold-note recall at 1, 3, 5, 10, and 20;
- every-gold note coverage where the cutoff is large enough;
- candidate count and runtime; and
- the rank of each gold source in the per-query output.

Also report ranking metrics conditional on the relevant gold evidence having
survived filtering. This separates a ranking failure from an unrecoverable
filtering miss.

The paper reports all of these metrics because they answer different
questions:

| Metric | What it measures | Why it matters |
| --- | --- | --- |
| Candidate any-gold survival | Whether filtering retains at least one annotated source | This is the maximum possible success rate for later ranking. |
| Candidate every-gold survival | Whether filtering retains every annotated source | Multi-source questions may require evidence that an any-gold metric ignores. |
| Gold recall | Fraction of annotated sources retained or packed | Shows partial loss even when a query still counts as a hit. |
| Note Hit@k | Whether at least one exact gold note occurs in the first `k` notes | Gives a familiar result-count view independent of note length. |
| Note MRR@k | Reciprocal rank of the first exact gold note, with zero beyond `k` | Measures how early the first supporting note appears, but does not measure whether all needed evidence is present. |
| Every-gold@k | Whether all annotated gold notes occur within the first `k` notes | Detects failures hidden by Hit@k and MRR. |
| Context any-gold coverage | Whether the packed context contains at least one exact gold note | This is the closest retrieval-only proxy for whether the answer stage receives supporting evidence. |
| Context gold recall | Fraction of exact gold notes in the packed context | Measures support for multi-note and multi-session answers. |
| Candidate count and retained fraction | How much material ranking must consider | Quantifies whether filtering actually reduces work. |
| Latency, index time, and index size | Retrieval cost | Prevents a small quality gain from hiding an impractical cost. |

Session metrics remain diagnostics when the output sent downstream consists of
notes. Retrieval coverage is not answer accuracy: an exact gold note can be
present without the answer model using it correctly, and an unannotated note
may sometimes contain equivalent evidence.

### Aggregation and table labels

- Show one row per ingestion model and benchmark before any aggregate.
- Label development, held-out evaluation, and all-query results explicitly.
- A **macro average** gives each benchmark equal weight. It describes average
  behavior across benchmark types but can look much lower than an individual
  benchmark when one benchmark, such as LoCoMo, is harder.
- A **micro average** pools queries and therefore weights benchmarks by their
  evaluable query counts. Always show that count beside the percentage.
- Do not call either average simply “overall accuracy.” Name the metric, unit,
  split, aggregation rule, token budget or rank cutoff, and denominator.

### Split-audit note

The current standalone Experiments 2–4 use the deterministic seed
`taggraph-query-to-tag-embedding-v1`, while Experiment 5 uses
`taggraph-ranking-v1`. Both assign whole memory cases rather than individual
questions, but they are different partitions: the corrected Qwen S-cleaned
exact-evidence evaluation denominators are 320 and 325, respectively. Their
tables are valid stage-specific held-out results, but must not be described as
one globally held-out end-to-end pipeline result. Before a final paper-wide
end-to-end claim, freeze one shared case manifest and rerun both ingestion
models and all reported benchmarks against it.

### Context-budget measurements

Final retrieval comparisons use downstream-token budgets rather than only a
fixed result count. Retrieval diagnostics retain 512 and 1,024 token stress
conditions. Downstream answering reports 2,048, 4,096, 8,192, and 12,288
reader-visible body-token budgets using the answer model's tokenizer. For each
budget record:

- at least one gold note present and mean gold-note recall;
- notes packed and distinct source sessions represented;
- tokens consumed and unused budget;
- repeated-note and repeated-session rates;
- context assembly time; and
- downstream answer accuracy when that stage is enabled.

Keep note cutoffs at 5, 10, and 20 for comparability, and report top 4, 8, 16,
and 24 as the approximate complete-note counterparts of the downstream body
budgets. A fixed note count must include its actual token distribution. Do not
hard-limit the result to one note per session: the preliminary audit found
that this can remove the exact supporting note. Test soft diversity and
redundancy costs instead.

The four budgets serve different purposes:

- **512 tokens** is a deliberately tight condition. It tests whether ranking
  puts a small amount of highly useful evidence first.
- **1,024 tokens** represents a compact retrieval allocation suitable when
  the answer prompt must reserve most of its context for instructions and the
  current conversation.
- **2,048 tokens** is the primary selection budget. It is large enough to hold
  several concise notes while still forcing ranking and redundancy decisions.
- **4,096 tokens** is the medium-context condition.
- **8,192 tokens** is directly comparable with several published memory
  systems whose mean query cost is approximately 8–12K tokens.
- **12,288 tokens** tests whether the remaining failure is evidence packing
  rather than filtering or reasoning.

These are retrieval-context allocations, not claims about a model's maximum
context window. The retrieval sweep counts untruncated wordpieces with the
pinned MiniLM tokenizer and labels those values **proxy tokens**. The answer
sweep instead uses `o200k_base`, removes generated tag headings before
counting, and packs only complete note bodies. A note that does not fit is
skipped so a later shorter note may still be admitted. The answer artifacts
record both body tokens and the API-reported final prompt tokens. Ranking order
does not change during packing.

### Research targets

The working target is more than 95% answer-supporting evidence coverage within
the selected context budget, more than 90% downstream answer accuracy, and 95%
as the downstream stretch target. Report 100% ceilings when measurable, but do
not optimize exact-source metrics as though an unannotated answer-equivalent
note were a failure. Use answer accuracy to distinguish annotation strictness
from an actual inability to answer.

### Required outputs

Each run should write a new, configuration-specific directory under
`<output-root>/<ingestion-model>/<experiment>/`. The canonical reviewer root is
`artifacts/evaluation_results/reviewer_full/`. Each experiment directory
contains:

```text
summary.csv          one row per configuration, benchmark, split, and cutoff
per_query.csv        candidates, ranks, gold IDs, misses, and subgroup fields
run.json             arguments, hashes, versions, timing, and selection rule
figures/             generated plots based only on saved tabular results
```

Do not overwrite results from a different configuration or code revision.
Plots and paper tables should be reproducible from `summary.csv` or
`per_query.csv`; they should not contain manually copied numbers.

### Comparisons

- Include all indexed candidates as the filtering ceiling.
- Include body-only, tag-only, and body-plus-tag baselines when applicable.
- Compare configurations on the same queries with paired deltas.
- Report query counts and missing-source coverage before aggregate metrics.
- Break results down by benchmark, question type, single versus multiple gold
  sources, history length, and candidate-set size when those fields exist.
- Record regressions as well as gains. Aggregate equality can hide different
  queries being gained and lost.

### Standard table or graph for each experiment

Every experiment should produce a complete summary table. It should also
produce the most useful visual below when the result has enough configurations
to justify one. These are analysis artifacts; none is assigned to the main
paper or appendix in advance.

| Experiment | Standard analysis artifact |
| --- | --- |
| Gold-source and answer presence | Coverage and issue-classification table |
| Baselines and ceiling | Table of coverage ceilings and retrieval metrics by benchmark |
| Query-to-tag matching | Normalization ablation, paired gain/loss table, and tag-budget curve |
| Hierarchy expansion | Coverage-versus-candidate-count curve by relation and hop count |
| Candidate-source fusion | Pareto plot of gold survival versus candidates retained |
| Ranking units, representations, signals, and weights | Note/session/hybrid table, signal ablation, coverage-versus-token curve, and weight heatmap |
| Graph ranking methods | Fixed-candidate table, graph-component ablation, and accuracy-latency Pareto plot |
| Filter-ranking and context packing | Evidence coverage versus token budget and redundancy |
| Chronological adaptive graph | Learning curve over replay time and adaptive-component ablation |
| Robustness and generalization | Benchmark and subgroup table with uncertainty intervals |
| Failure and recovery analysis | Paired case table identifying evidence behind gains and losses |
| Downstream answer utility | Retrieval, answer quality, context size, latency, and cost table |

## Experiment 1: gold-source and answer presence

**Runner:** [`experiments/source_coverage.py`](experiments/source_coverage.py)

**Report:** [`experiments/source_coverage.md`](experiments/source_coverage.md)

**Question:** Before filtering or ranking, is every annotated evidence source,
session, or answer marker present in the benchmark source and the ingested
TagGraph corpus? If it is absent, is the cause an invalid annotation, a valid
source that produced no note, an overly strict exact-string check, or a
semantic alias that needs review?

This experiment performs no retrieval and computes no ranking metrics. For
identity-labeled benchmarks it compares gold IDs with source interactions,
indexed notes, and sessions. It separately audits exact LoCoMo evidence turns
and LongMemEval message-level `has_answer` interactions, including literal
source-text preservation in their mapped notes. For ATANT it checks both the benchmark's strict
content-marker rule and conservative token-normalized marker coverage. ATANT
note bodies preserve the original batch text verbatim; its expected markers
sometimes use semantic shorthand that never appears literally in the source,
so strict marker mismatch does not imply ingestion loss. The audit excludes
generated tag headers from all source-content comparisons.

Run:

```bash
.venv/bin/python -m src.evaluations.tag_graph.retrieval.experiments.source_coverage \
  --benchmark locomo --benchmark atant --benchmark longmemeval --benchmark longmemeval_s_cleaned \
  --ingestion-model qwen3-small \
  --corpus-version main \
  --output-dir artifacts/evaluation_results/reviewer_full/qwen3-small/source_coverage
```

The experiment writes `summary.csv`, `summary.md`, `per_query.csv`,
`issues.csv`, and `run.json`. `issues.csv` contains every query requiring an
annotation explanation or semantic review.

**Final result for the measured units:** Both model conditions contain answer
evidence for all 1,835 ATANT questions. Every valid LoCoMo evidence turn maps
to a particular indexed note containing its labeled source text. All 500
LongMemEval-oracle gold-session sets are represented; all exact `has_answer`
notes and their marked source messages are also present for the 479 positive
cases. The completed S-cleaned populations contain every exact evidence note
for 470 Qwen3-small and 405 Gemma positive cases; 20 and 18 completed cases,
respectively, are abstentions with no positive message label. All current
LongMemEval manifests record `role_aware_messages_v2`. Four LoCoMo questions
have no evidence IDs, and three others contain one invalid extra ID. Exact
note relevance never credits unrelated notes from the same gold session.

## Preliminary ranking baseline: deferred until the ranking phase

**Implementation:** `experiments/baselines.py`

**Question:** What performance is available before changing any retrieval
component, and what upper bounds come from source coverage?

Compare:

- all indexed notes or sessions with the current ranker;
- BM25;
- current TagGraph localized ranking with and without TF-IDF;
- current TagGraph diffusion ranking;
- random ordering as a scale check; and
- oracle ordering or oracle candidate membership when the benchmark permits
  it.

This runner has already produced preliminary reference numbers, but it is not
part of Experiment 1. Retain it for the later ranking phase, after source
coverage, filtering, and candidate-generation behavior have been established.

Run:

```bash
.venv/bin/python -m src.evaluations.tag_graph.retrieval.experiments.baselines \
  --benchmark locomo --benchmark atant --benchmark longmemeval --benchmark longmemeval_s_cleaned \
  --ingestion-model qwen3-small \
  --corpus-version main \
  --output-dir artifacts/evaluation_results/relation_hierarchy_v1/experiments/qwen3-small/baselines
```

Controlled raw-text and native-memory comparisons use the shared retrieval
evaluator. Run one benchmark per invocation so the dataset and corpus identity
are explicit in each manifest. For example, the LongMemEval oracle comparison
is:

```bash
.venv/bin/python -m src.evaluations.retrieval.compare_methods \
  --benchmark longmemeval \
  --dataset benchmark/longmemeval/longmemeval_oracle.json \
  --method bm25 --method tfidf \
  --document-view raw_turn --document-view raw_session \
  --method tag_graph --method tag_graph_tfidf --method adaptive_graph \
  --document-view native \
  --corpus-root data/four_pass_ingestion/longmemeval/longmemeval_oracle/tag_graph/openai/qwen3-small \
  --note-identity-version role_aware_messages_v2 \
  --output-dir artifacts/evaluation_results/retrieval_comparison/longmemeval/qwen3-small
```

The same command structure applies to ATANT, LoCoMo, and LongMemEval
S-Cleaned with their corresponding dataset, split, corpus root, and note
identity. See `src/evaluations/retrieval/README.md` for the representation and
reporting contract.

The experiment writes `summary.csv`, `summary.md`, `per_query.csv`,
`source_coverage.csv`, and `run.json`. The oracle row orders all relevant
sources that are actually present in the index first; it therefore measures
the indexed-source ceiling and does not represent a deployable method. ATANT
does not expose a count of distinct gold source units, so its recall and
every-gold fields remain empty while hit rate and MRR are still reported.
The rankers retrieve only through the largest requested cutoff; the separate
source-coverage audit scans the complete index.
Queries with a known gold-source count of zero remain in `per_query.csv` but
are excluded from aggregate retrieval metrics and counted separately from
evaluable queries.

## Experiment 2: query-to-tag matching

**Runner:**
[`experiments/query_to_tag_matching.py`](experiments/query_to_tag_matching.py)

**Report:**
[`experiments/query_to_tag_matching.md`](experiments/query_to_tag_matching.md)

`query_normalization.py`, `tag_matching.py`, and
`query_to_tag_matching_report.py` are internal sweep and reporting modules
called by the public runner.

**Question:** Given a query, which tags should match, which matching tags
should be selected, and do those tags retain the specific generated notes
derived from the exact labeled evidence turns?

Normalization and tag scoring operate in the same pipeline stage. They are
therefore reported as two controlled sweeps within one experiment rather than
as separate experiments.

### Sweep A: normalization ablation

Hold the matcher fixed as a simple Boolean query-word-to-tag overlap and vary:

- all surface words, as a control that retains stopwords;
- exact normalized content words after stopword removal;
- conservative singular/plural matching;
- conservative verb-form matching such as `listen` and `listening`;
- the combined plural and verb rules; and
- the complete shared comparison rules, including the small curated lexical
  families already used by tag reuse.

This sweep establishes which surface forms count as the same word. It reports
the resulting gold coverage and candidate-set size, so it evaluates
normalization through its effect on query-to-tag matching.

### Sweep B: tag representation, scoring, and selection

Hold the selected comparison rules fixed and vary:

- complete leaf-path matching;
- component-level matching with scores added across levels;
- component-level matching using only the strongest level;
- fixed hierarchy depths and deepest-match backoff;
- mixed-depth candidates;
- query-term rarity, hierarchy depth, tag fan-out, and question facet;
- branch diversity;
- bounded WordNet synonym expansion;
- separate literal and synonym-expanded rankings merged by reciprocal rank;
- dense cosine matching against complete leaf tag paths;
- dense cosine matching against each path level with max aggregation;
- dense-only and lexical-plus-dense candidate sets;
- cosine thresholds from 0.10 through 0.60; and
- fixed tag budgets of 1, 3, 5, 10, 20, and 50.

The primary filtering comparison uses every positively matching tag, with no
fixed tag-count limit. Fixed budgets remain secondary diagnostics showing how
coverage changes when the matched set is truncated. For lexical and WordNet
matching, “positive” means that at least one normalized query form intersects
the tag. For dense matching, “positive” means that cosine similarity meets the
condition's pinned threshold.

The WordNet conditions provide limited semantic aliases, such as `partner`
and `spouse`; the dense conditions use pinned
`sentence-transformers/all-MiniLM-L6-v2` embeddings. Each ingestion model
preserves two selections independently on development histories. The
answerability-first track stays within 0.5 percentage points of the best
any-evidence coverage on every benchmark; the completeness-first track applies
the same rule to every-evidence coverage. Each track then selects the setting
with the smallest macro candidate fraction. Tag vectors are cached
under `data/model_cache/tag_embeddings/`, and the output records cold index
time, warm latency, cache size, exact-note reachability, and candidate-set
size. Experiment 5 separately evaluates the same pinned model over every
note's tag paths, body, and their combination for ranking after candidate
generation.

All sweeps are tag-only, use no post-selection hierarchy expansion, and do no
downstream candidate ranking. The default candidate unit is a generated note
for every benchmark. LoCoMo dialogue-turn IDs and LongMemEval message-level
`has_answer` IDs map directly to their derived notes; unrelated notes from the
same source session are neither selected automatically nor labeled relevant.
Positive-evidence metrics exclude LongMemEval abstention cases, which have no
`has_answer` message. `--candidate-unit session` is retained only to reproduce
the earlier session-expanded diagnostic.

The primary objective at this stage is exact-evidence reachability relative to
the availability ceiling established by Experiment 1. Tag budgets trace the
tradeoff between exact-note reachability and candidate count; a small budget
is not considered successful merely because it removes many candidates.
Compare candidate sizes only after checking at-least-one, every-evidence, and
mean exact-note recall.

Run the complete experiment and generate its combined report:

```bash
.venv/bin/python -m \
  src.evaluations.tag_graph.retrieval.experiments.query_to_tag_matching \
  --benchmark locomo --benchmark atant --benchmark longmemeval --benchmark longmemeval_s_cleaned \
  --ingestion-model qwen3-small \
  --corpus-version main \
  --output-dir \
  artifacts/evaluation_results/reviewer_full/qwen3-small/query_to_tag_matching
```

The output directory contains the combined report and nested raw sweep
directories with complete per-query results. Add `--embedding-only` to rerun
the dense sweep and rebuild the report without recomputing lexical sweeps. The
default dense run is offline; add `--allow-model-download` only when the pinned
model is absent. Model files live under `data/model_cache/huggingface/`, and
derived tag vectors live under `data/model_cache/tag_embeddings/`; both are
ignored by Git and may be deleted after the results are written.

**Completed result:** The completeness-first track selects dense-only
independent-level matching: cosine 0.15 for Qwen and 0.10 for Gemma. On held-out
histories, every-gold coverage is 99.16%/99.69% for ATANT, 99.63%/99.25% for
LoCoMo, and 100% for both LongMemEval conditions (Qwen/Gemma). The filters keep
83.38%/92.19% of ATANT notes, 83.50%/84.44% of LoCoMo notes, 97.43%/99.19% of
oracle notes, and 63.61%/81.92% of S-Cleaned notes. The canonical report and
CSV artifacts include any-gold coverage, every-gold coverage, mean recall,
mean note count, percentage kept and removed, zero-candidate rate, latency,
the complete threshold sweep, and per-query misses. The answerability-first
track selects dense full-path matching at 0.15 for Qwen and 0.20 for Gemma. It
removes substantially more notes and is carried forward so ranking and
answering can measure whether compact context outweighs lower evidence
completeness. Final pipeline selection uses development results only.

## Experiment 3: tag and note-text candidate fusion

**Runner:** [`experiments/tag_text_fusion.py`](experiments/tag_text_fusion.py)

**Report:** [`experiments/tag_text_fusion.md`](experiments/tag_text_fusion.md)

**Question:** Starting from each of Experiment 2's two selected tag filters,
can note-body text and 5W facets recover missing evidence without expanding
every history?

Run two predeclared tracks and give each its own selected configuration and
result tables:

- **answerability first:** start from Experiment 2 `selected_any.json` and
  select by near-best development any-evidence coverage before candidate size;
- **completeness first:** start from `selected_every.json` and select by
  near-best development every-evidence coverage before candidate size.

Within each track compare the staged channels:

- lexical tags;
- embedding-only tags;
- the track-selected dense tag filter;
- the selected dense tag filter plus morphological note-body matches; and
- 5W-facet expansion when the preceding candidate set is empty, contains at
  most one or two units, or unconditionally as a coverage ceiling.

The two-tier condition must retain candidate provenance so the ranker can tell
whether a candidate came from tags, body text, hierarchy expansion, or several
sources.

Fixed tag/body quotas and total candidate budgets require an ordering within
each tier. They are evaluated later with the filter-ranking interaction rather
than being treated as unordered filtering.

Run:

```bash
.venv/bin/python -m src.evaluations.tag_graph.retrieval.experiments.tag_text_fusion \
  --benchmark atant --benchmark locomo --benchmark longmemeval --benchmark longmemeval_s_cleaned \
  --ingestion-model qwen3-small \
  --corpus-version main \
  --experiment2-selection \
  artifacts/evaluation_results/reviewer_full/qwen3-small/query_to_tag_matching/note_filtering/dense/selected_any.json \
  --selection-objective any \
  --output-dir artifacts/evaluation_results/reviewer_full/qwen3-small/tag_text_fusion/any
```

Repeat with `selected_every.json`, `--selection-objective every`, and the
`tag_text_fusion/every` output directory. The public experiment runner performs
both automatically. Selection uses the same stable case-level development
split as Experiment 2. Each track stays within 0.5 percentage points of its
best per-benchmark development objective, then minimizes macro candidate
fraction independently for each ingestion model.

**Completed result:** Under the predeclared 0.5-point development band, both
tracks and both models select the unexpanded `tags` condition. Body and 5W
expansion improve evidence coverage, but the gains remain inside the band and
come with larger candidate sets. The at-most-two 5W gate reaches 100% held-out
ATANT any-evidence coverage for both answerability-first tracks. Unconditional
5W expansion reaches 100% held-out any-evidence coverage on all benchmark
conditions but retains 89.71-91.55% of S-Cleaned notes. On the
completeness-first tracks, one-term body fusion raises LoCoMo every-evidence
coverage to 100% while retaining 93.35% of Qwen notes and 95.12% of Gemma
notes. These recovery configurations remain explicit candidates for ranking
and answering even though they are not the selected Experiment 3 filters.

### Filtering compactness audit

Before ranking, run
[`filter_compactness.py`](experiments/filter_compactness.py) to reconstruct the
frozen candidate policy and measure how many unannotated notes survive. Its
interpretation and current results are in
[`filter_compactness.md`](experiments/filter_compactness.md). This is a
diagnostic for Experiments 2 and 3 rather than a separate numbered experiment.
It identifies broad dense matches and repeated entities that should be pruned
before adding more ranking complexity. Placeholder and empty tag paths are
already excluded by the shared feature and tag-node builders.

The compactness follow-up is
[`filter_compactness_sweep.py`](experiments/filter_compactness_sweep.py), with
its protocol and results in
[`filter_compactness_sweep.md`](experiments/filter_compactness_sweep.md).
Specificity, full-path, facet-competition, lexical, IDF-body, whole-note
MiniLM, body-overlap, and bounded fringe-recovery conditions are compared
under a paired every-gold-first development gate. No compact uniform setting
preserves the current filter on evaluation queries. Current plus dense top-96
body-fringe recovery reaches observed 100% every-gold retention on LoCoMo and
both LongMemEval variants, while retaining 93.27%, 98.20%, and 71.73% of their
notes respectively. Because this completeness point was identified after the
evaluation sweep, it must be frozen and reconfirmed before becoming a paper
headline.

The graded-filter follow-up is
[`graded_filter_scoring.py`](experiments/graded_filter_scoring.py), documented
in [`graded_filter_scoring.md`](experiments/graded_filter_scoring.md). It tests
24 label-free scoring rules, including the intended hard order in which a
complete hierarchy-path match outranks an isolated component match such as
`what: john`. The development-selected rule uses a 0.25 full-path entry gate,
keeps absolute tier order, and applies the combined tag, lexical, and body
score only within a tier. On held-out LoCoMo, LongMemEval oracle, and
S-Cleaned queries, it raises the macro every-gold coverage-curve AUC from
0.8234 to 0.8762 and reduces the mean note fraction required to include the
last gold note from 24.69% to 15.81%. This score is an Experiment 5 input, not
a new candidate ceiling: it must be evaluated inside both the current compact
pool and the top-96 completeness pool.

Representation-changing filter extensions remain explicit follow-ups:
retrieval-trained E5/BGE encoders, deterministic query entity/date/relation
fields, conditional recovery when the top tier is weak, and held-out plus
second-model confirmation of the tier thresholds.

The completed two-model exhaustive tier matrix is documented in
[`tier_filter_matrix.md`](experiments/tier_filter_matrix.md). Each model run
evaluates 321 candidate pools and 63 score rules. Qwen development selects a
0.25 full-path tier; Gemma selects 0.20. Both select the combined score inside
each tier. The final method does not use those independent winners. Joint
development selection freezes dense top-96 candidates, a 0.25 full-path-first
tier, and the combined within-tier score for both corpora. Qwen's shared pool
retains 87.73% of held-out exact-benchmark notes and preserves every gold note;
Gemma retains 84.22% and reaches every gold note for 99.96% of benchmark-macro
queries. The two Gemma omissions are in LoCoMo. A shared conservative recovery
rule restores observed 100% on both models but raises retained-note fractions,
especially on S-Cleaned, and is therefore a recall operating point rather than
the primary filter. See
[`joint_filter_selection.md`](experiments/joint_filter_selection.md) and
[`filter_recovery_audit.md`](experiments/filter_recovery_audit.md).

## Experiment 4: hierarchy expansion

**Runner:** [`experiments/hierarchy_expansion.py`](experiments/hierarchy_expansion.py)

**Report:** [`experiments/hierarchy_expansion.md`](experiments/hierarchy_expansion.md)

**Question:** After a query matches a tag, which graph relatives add useful
evidence at an acceptable candidate cost?

Experiment 3's selected tag-only result supports the narrower claim that the
ingested tags are effective routing metadata. It does not show that body, 5W,
or graph recovery is useless: those channels recover evidence but must justify
their candidate cost in ranking and answering. Experiment 4 therefore treats
body and 5W as optional factors instead of inheriting one fixed Experiment 3
pipeline.

Graph traversal mechanically requires a matched tag as its seed, so the
revised experiment begins from both Experiment 2 tracks. For each ingestion
model and track, compare tags only, tags plus body, tags plus gated 5W, tags
plus graph relatives, tags plus body plus graph, and tags plus gated 5W plus
graph. This isolates the graph contribution and tests whether structural and
textual recovery find different misses.

Within each combination rerun:

- the matched tag only;
- parent expansion;
- parent and grandparent expansion;
- child or descendant expansion;
- sibling expansion through a shared parent;
- frequency gates that prevent broad nodes from expanding everywhere;
- maximum sessions or notes contributed by one branch; and
- a gate that expands only when the frozen filter returned at most one
  candidate.

Use Experiment 3's one-term body match and at-most-two 5W gate as the controlled
recovery settings. Keep unconditional 5W only as a coverage ceiling because it
retained about 90% of S-Cleaned notes.

Select a development Pareto set containing the best any-gold configuration,
best every-gold/recall configuration, smallest near-best candidate set, and
best graph-recovery configuration. Report candidates added and gold evidence
recovered uniquely by body, 5W, and graph sources. Freeze that set before
ranking and answering; later development results may choose among it, while
held-out answering remains final evaluation.

Report results by matched hierarchy level and branch frequency. This reveals
whether a gain comes from meaningful structure or a very broad parent that
behaves like an almost-global match.

The following command currently reproduces the historical implementation. The
runner must first be updated for the two tracks and controlled combination
matrix:

```bash
.venv/bin/python -m src.evaluations.tag_graph.retrieval.experiments.hierarchy_expansion \
  --benchmark atant --benchmark locomo --benchmark longmemeval --benchmark longmemeval_s_cleaned \
  --ingestion-model qwen3-small \
  --corpus-version main \
  --output-dir artifacts/evaluation_results/reviewer_full/qwen3-small/hierarchy_expansion
```

**Historical Qwen-only preliminary result:** One-hop sibling expansion raises ATANT any-gold survival
from 97.98% to 98.26%, recovering 5 remaining misses while increasing the mean
candidate set from 2.490 to 2.792 notes. A three-unit branch cap retains 4 of
those gains with 2.674 candidates. LoCoMo and LongMemEval oracle have no
any-gold gain because the frozen filter is already at 100%; LongMemEval-S-cleaned
was absent from this historical run. The fresh two-model rerun evaluates all
completed S-cleaned cases. Carry the sibling and capped conditions into
ranking as lower-priority candidate sources rather than selecting an
unconditional hierarchy rule now.

## Experiment 5: ranking units, representations, signals, and weights

**Canonical runner:** [`experiments/ranking.py`](experiments/ranking.py)

**Consolidated report:** [`experiments/ranking.md`](experiments/ranking.md)

**Existing supporting runners and reports:**
[`ranking_features.py`](experiments/ranking_features.py),
[`ranking_features.md`](experiments/ranking_features.md),
[`ranking_neural.py`](experiments/ranking_neural.py), and
[`ranking_neural.md`](experiments/ranking_neural.md)

**Question:** Once a candidate set is fixed, should retrieval order notes,
sessions, or both, how should each unit be represented, and which combination
of lexical, tag, semantic, structural, temporal, and answer-bearing signals
best selects the evidence sent to the answer model?

Experiment 5 keeps the candidate filter fixed while ranking representations
and signals are compared. Experiments 5A–5C and 5N are the earlier
session-level diagnostics. Experiments 5D and 5E rerun the comparison at the
actual note and token-budget level and select the consolidated ranking
configuration. Graph-specific rankers and graph ablations are evaluated next
in Experiment 6.

Retrieval configuration selection uses development retrieval metrics. After
that selection is frozen, run downstream answering for the selected ranker,
the strongest deterministic baseline, and the oracle ceiling. Report the
benchmark-native `answer_score` beside note MRR, Hit@k, gold recall, context
coverage, and token use on the same queries. Answer accuracy is therefore a
reported outcome of Experiment 5 and every later end-to-end experiment; it is
not postponed until Experiment 11 and does not tune the retrieval weights.

The completed phase was designed around gold source sessions. For LoCoMo it
concatenates the notes from each source session and gives that session one
rank. Its MRR is therefore a session-selection diagnostic. It does not measure
the order of the individual notes eventually sent to an answer model.

### Experiment 5A: basic deterministic signals — historical session diagnostic

The completed runner tests each signal alone:

- normalized note-body overlap, body IDF, BM25, phrase overlap, rare exact
  terms, and note focus;
- flat tag overlap, tag IDF, tag specificity, and 5W compatibility;
- candidate-source priority and agreement between tag, body, and 5W channels;
  and
- unconditional recency and query-sensitive recency.

It also tests text-only and tag-only combinations, body-versus-tag weights of
25/75, 50/50, and 75/25, source-priority weights of 0%, 10%, 25%, and 50%, and
10% unconditional or query-sensitive recency. These are a limited diagnostic
grid. They do not establish that the selected 25% source prior is the global
optimum; 25% and 50% tie on every development selection metric.

### Experiment 5B: additional structured signals — historical session diagnostic

The fixed-candidate runner adds deterministic signals for capitalized entity
terms, explicit dates, distance between matching concepts, planned/completed/
canceled/denied/hypothetical status agreement, and newer evidence that appears
to update a current state. It also evaluates duplicate penalties during
top-five selection. Every raw and normalized component is recorded in
`candidate_scores.csv`, and each structured component has a direct removal
test from the selected score.

These are auditable surface-text heuristics rather than model-based named
entity or semantic scores. Hierarchy distance and branch size do not apply to
the frozen Experiment 3 candidates. The current paper instead reports the
Experiment 4 hierarchy expansion directly as candidate recovery with its
associated candidate cost.

### Experiment 5C: systematic weight selection — historical session diagnostic

The systematic sweep groups evidence into lexical, tag, source provenance,
and structured signals. It tries all 25-percentage-point group allocations
that retain lexical or tag evidence, with either 0% or 10% query-sensitive
recency, for 60 grid configurations. The full experiment evaluates 100
conditions after single-signal, legacy-combination, removal, and diversity
conditions are included. Weights are selected using the case-grouped
development split and evaluated once on held-out cases.

Run:

```bash
.venv/bin/python -m src.evaluations.tag_graph.retrieval.experiments.ranking_features \
  --benchmark locomo --benchmark atant --benchmark longmemeval --benchmark longmemeval_s_cleaned \
  --corpus-version main \
  --output-dir artifacts/evaluation_results/relation_hierarchy_v1/experiments/ranking_features
```

This supporting runner is retained only to reproduce the historical Qwen
session diagnostic. The canonical two-model Experiment 5 runner is
`ranking.py` below.

**Historical Qwen-only preliminary result (rerun required):** The development split selects 25% lexical, 25% tag, and
50% structured evidence, with zero source-provenance and direct recency weight.
It reaches held-out macro MRR@5 of 0.8984, compared with 0.8830 for the earlier
5A selection. The gain is concentrated in LoCoMo, where MRR@5 rises from
0.7473 to 0.7928 and Hit@1 rises from 64.73% to 71.44%. ATANT changes from
0.9016 to 0.9025. LongMemEval oracle remains non-discriminative because every
condition places a gold session first. Removal tests show the clearest gains
from explicit date agreement and concept proximity; entity matching is
slightly positive, while status, supersession, and diversity are neutral at
aggregate level. Experiment 5D determines which parts remain useful when
individual notes are the retrieval unit.

### Experiment 5N: neural session-ranking diagnostic — historical session diagnostic

The neural extension tested embeddings, cross encoders, entity overlap, and
NLI on the same synthetic session candidates. MiniLM embeddings at 25% raised
held-out session MRR@5 from 0.9025 to 0.9069 on ATANT and from 0.7928 to 0.7993
on LoCoMo, adding about 5 ms per LoCoMo query after offline indexing. The
MiniLM cross encoder reached 0.9104 and 0.8068, respectively, but added about
378 ms per LoCoMo query.

The follow-up audit found that every LoCoMo session's tag prefix already
exceeded MiniLM's 256-token window, so the embedding condition saw no note
body. These results are retained as explicit session and tag-semantics
diagnostics. They are not the final semantic ranking result.

### Experiment 5D: retrieval unit and embedding representation — shared base sweep complete

This phase is implemented in the canonical `ranking.py` runner and reported
in `ranking.md`.

**Question:** Should retrieval rank notes directly, select sessions first, or
combine both, and which semantic representation preserves the useful content?

This phase establishes the retrieval unit before more graph features or
adaptive behavior are added.

A preliminary audit of the session-selected 75/25 deterministic and MiniLM
score gives exact-source note MRR 0.5364 and note Hit at 5, 10, and 20 of
68.5%, 77.5%, and 83.3%. At 2,048 proxy tokens it retrieves at least one gold
note for 81.3% of labeled LoCoMo queries. These are diagnostic starting values:
the score was selected for session ranking, the embedding saw truncated
session inputs, and the token count did not yet use the downstream model's
tokenizer.

#### Experiment 5D.1: causal units and labels

Create one explicit candidate record per note, retaining its source session,
source message identities, timestamp, tags, 5W fields, and Pass 1 metadata.
Define two different relevance views:

- **exact-source relevance:** the note maps to an annotated source message;
- **answer sufficiency:** the note or selected note set contains enough
  information to answer, measured later by the answer model.

Session MRR remains available as a diagnostic. Note MRR, Hit, Recall, and
token-budget coverage become the primary retrieval measurements.

#### Experiment 5D.2: embedding representation

Embed each note separately so a long source session cannot truncate every
body. Compare:

- tags only;
- note body only;
- tags followed by body in one input;
- separate tag and body embeddings with development-selected fusion weights;
- one vector per note with session score computed from the maximum note,
  top-note mean, or soft maximum;
- fixed-size chunks of the complete session; and
- a pinned longer-context embedding model only if its quality gain justifies
  its memory and latency.

Record the model revision, tokenizer limit, actual tokens observed, truncation
rate, offline indexing cost, index size, and warm query latency. Tag and body
scores must remain separate in saved outputs so the paper can show which
channel supplies each gain.

#### Experiment 5D.3: retrieval-unit strategies

Compare under identical filters and token budgets:

1. **Note first:** rank all candidate notes directly.
2. **Session first:** rank sessions, then rank notes inside the selected
   sessions.
3. **Session diverse:** reserve evidence slots across several top sessions.
4. **Hybrid:** rank notes globally while using the containing session's score
   as a bounded prior.
5. **Chunked session:** rank session chunks and map selected chunks back to
   their constituent notes.

Do not compare five sessions with five notes as if they cost the same. Report
all methods at the shared token budgets and also retain note Hit at 5, 10, and
20 for comparability.

#### Experiment 5D.4: answer-bearing and temporal note signals

Test retrieval features already supported by stored data before requesting a
new ingestion:

- Pass 1 question, answer, fact, plan, uncertainty, or related classifications;
- penalties for question-only notes when the query requests an answer;
- note recording time and extracted event time;
- deterministic resolution of relative phrases such as “last year” against
  the note or session date;
- compatibility with temporal constraints in the query; and
- support from multiple notes when one note alone is incomplete.

Only propose an ingestion change after showing that the needed Pass 1 or
source-time information is absent or unusable.

Run:

```bash
.venv/bin/python -m src.evaluations.tag_graph.retrieval.experiments.ranking \
  --phase last-gold-weight-search --search-profile core-base \
  --benchmark locomo --benchmark longmemeval --benchmark longmemeval_s_cleaned \
  --ingestion-model qwen3-small \
  --corpus-root data/four_pass_ingestion/relation_hierarchy_v1 \
  --filter-candidates artifacts/evaluation_results/reviewer_full/qwen3-small/filter_recovery_audit/candidate_sets.csv \
  --filter-policy standard --evaluation-split development --summary-only \
  --output-dir artifacts/evaluation_results/reviewer_full/qwen3-small/ranking_universal_standard_development
```

Primary outputs are a retrieval-unit comparison, a tag-versus-body embedding
ablation, truncation statistics, coverage-versus-token curves, and latency.

### Experiment 5E: consolidated ranking selection and explicit results — shared base selected

Retest the useful deterministic components from Experiments 5A–5C on notes,
then combine them with the selected Experiment 5D representation. Choose
weights on development histories only. The final Experiment 5 report must
separate:

- the original synthetic-session results;
- exact-source note ranking;
- session-first, note-first, and hybrid ranking;
- tag-only, body-only, and separate tag-plus-body embeddings;
- results at each note cutoff and token budget;
- filtering misses from ranking misses;
- answer-equivalent notes from exact annotated-source notes when downstream
  judgments are available; and
- offline indexing cost, online latency, and storage.

The headline table must report every benchmark separately before any macro
average. It must state the selected weights and score formula directly, show
all development-selected ablations, and include paired counts of queries
gained and lost. The shared base is frozen before targeted auxiliary and graph
reranking; only a development-validated improvement replaces it.

**Historical broad-sweep result:** The earlier two-model sweep selected a
note-level score with 50% deterministic evidence, 50% MiniLM similarity over
the note's tag paths and body, and a 50% session prior; Gemma additionally
selected 10% query-sensitive temporal evidence. Those token-budget results are
retained as ablations. They predate the corrected frozen-candidate
minimum-last-gold-rank run and are not its paper result.

### Experiment 5F: minimum last-gold rank — shared base result complete

The ranking objective is the **rank `R` of the final annotated gold note**.
For example, gold notes at ranks 1, 2, and 5 give an objective value of 5.
For a query with `G` gold notes whose last gold appears at rank `R`, report:

- notes to all gold: `R`;
- non-gold notes before the last gold: `R - G`; and
- all-gold note concentration: `G / R`, with zero when the ranking cannot
  reach every gold note.

Report every-gold coverage at 4, 8, 12, 16, 20, and 24 notes for all evaluable
queries and for the multi-gold subset. Token budgets remain secondary cost
views. The canonical development selection minimizes mean `R`, then mean `R`
on multi-gold questions. Every@4, Every@8, and Every@12 break ties. Excess,
concentration, token coverage, and MRR do not choose the canonical ranker.

The sweep adds three label-free set-ranking signals after the existing
pointwise relevance score:

- a duplicate penalty based on body-token containment with earlier notes;
- an uncovered-query-aspect bonus based on query terms newly supplied by a
  candidate's body or tags; and
- a soft repeated-session penalty, without a hard session cap.

Each signal is tested alone at small weights and in combined settings from two
strong pointwise seeds. Only the first 24 notes are reranked; the remaining
base order is appended unchanged. The implementation is
[`src/methods/tag_graph/retrieval/evidence_concentration.py`](../../../methods/tag_graph/retrieval/evidence_concentration.py).

Fresh canonical runs calculate note-body tokens without generated tag or date
headings. Existing complete rankings can be migrated without recomputing
embeddings:

```bash
.venv/bin/python -m \
  src.evaluations.tag_graph.retrieval.experiments.ranking \
  --analyze-ranked-results \
  artifacts/evaluation_results/reviewer_full/qwen3-small/ranking_exact_evidence/selected_per_query.csv \
  --output-dir \
  artifacts/evaluation_results/reviewer_full/qwen3-small/ranking_exact_evidence
```

The current paper run first compares a reproducible 43-condition `core-base`
profile on Qwen3-small and Gemma development histories. It tests deterministic
profiles, four tag/body embedding representations, 30/50/70% neural weights,
and direct-note versus maximum/top-three session priors. Both models
independently select, and a worst-model-first joint selector confirms:

```text
lastgold_combined_n50_max30
```

This is 50% deterministic evidence, 50% MiniLM similarity over each note's
combined tags and body, and a 30% prior from the highest-scoring note in the
same source session. Held-out exact-source results are:

| Ingestion | Benchmark | Evaluable | Reachable | Every@4 | Every@8 | Every@12 | Every@20 | Mean final-gold rank |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-small | LoCoMo | 893 | 100.00% | 59.91% | 69.99% | 75.36% | 79.51% | 29.00 |
| Qwen3-small | LongMemEval oracle | 327 | 100.00% | 72.78% | 91.13% | 95.41% | 98.47% | 4.10 |
| Qwen3-small | LongMemEval S-cleaned | 325 | 100.00% | 63.38% | 83.08% | 89.23% | 92.62% | 7.01 |
| Gemma | LoCoMo | 893 | 100.00% | 60.58% | 71.22% | 75.70% | 80.40% | 25.98 |
| Gemma | LongMemEval oracle | 327 | 100.00% | 75.23% | 91.13% | 96.33% | 99.39% | 3.80 |
| Gemma | LongMemEval S-cleaned | 318 | 100.00% | 67.61% | 83.96% | 90.25% | 94.97% | 6.06 |

The exact-benchmark macro Every@12 is 86.67% for Qwen and 87.43% for
Gemma. The standard filter reaches every gold note on these held-out
partitions, so the remaining failures are ordering failures. LoCoMo's
multi-gold subset is the dominant tail; Oracle and S-cleaned primarily leave
multi-session and temporal aggregation cases. See `ranking.md` for MRR,
token-budget coverage, subgroup results, commands, and the shared score
formula.

The exhaustive 437-condition builder remains available for follow-up work.
The current staged design next tests answer-bearing, temporal, evidence-set,
and graph bonuses only around the shared base rather than rerunning the full
Cartesian product.

#### Archived pre-universal-filter ranking history

The previous Qwen selection provides the baseline below on held-out queries.
These numbers measure its existing ordering. Its inherited coarse grid was
not designed to minimize the final gold rank.

| Benchmark | Every@4 | Every@8 | Every@12 | Every@16 | Every@20 | Every@24 | Mean notes to all | Mean excess | Concentration |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ATANT | 81.78% | 83.15% | 83.15% | 83.15% | 83.15% | 83.15% | 1.41 | 0.23 | 76.23% |
| LoCoMo | 60.81% | 70.10% | 75.03% | 77.49% | 80.07% | 80.96% | 28.92 | 27.49 | 50.58% |
| LongMemEval oracle | 66.97% | 88.38% | 93.88% | 96.02% | 97.55% | 99.08% | 4.36 | 2.53 | 63.54% |
| LongMemEval S-cleaned | 61.44% | 82.45% | 89.03% | 90.28% | 91.54% | 94.36% | 6.94 | 5.05 | 59.91% |

For the 201 held-out S-cleaned multi-gold queries, every-gold coverage is
46.77%, 76.12%, 85.57%, 87.06%, 89.05%, and 93.53% at the same cutoffs. The
mean is 8.67 notes to all gold, including 6.25 excess notes. This is the main
room for the revised ranker to improve.

The older Gemma artifact saves only a top-20 prefix and predates the final
exact-note output schema. It can reproduce exact Every@4 through Every@20
values and a conservative concentration lower bound, but a fresh canonical
Gemma run is required for a directly comparable selected result.

**Archived coarse-grid Qwen3-small baseline (historical 499-complete-case corpus):** The
lowest-last-gold-rank row chooses a 50/50 deterministic and combined tag/body
MiniLM score with a 50% prior from the mean of the session's best three notes.
The separate normalized-concentration objective chooses 25% separate tag/body
MiniLM, a 25% maximum-session prior, 10% answer-bearing evidence, 10% temporal
evidence, then a 10% duplicate penalty, 10% uncovered-query-term bonus, and 5%
repeated-session penalty over the first 24 notes. The table below
macro-averages the four benchmarks, giving each benchmark equal weight.

| Evaluation operating point | Mean last-gold rank | Multi-gold mean last-gold rank | Mean non-gold before last | Concentration | Every@4 | Every@8 | Every@12 | Every@20 | Every@24 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Current 2K-coverage selection | 10.40 | 29.14 | 8.81 | 61.97% | **67.63%** | **81.13%** | 85.09% | 88.25% | 89.24% |
| **Lowest last-gold rank in coarse grid** | **10.30** | **28.63** | **8.71** | 61.24% | 66.95% | 80.97% | **85.13%** | **88.26%** | **89.55%** |
| Normalized-concentration set reranker | 11.63 | 30.86 | 10.05 | **65.44%** | **70.14%** | 80.73% | 83.95% | 86.94% | 87.97% |

The 0.10-rank difference between the first two rows only identifies the best
member of that coarse grid. The dedicated search tests 437 configurations:
finer embedding and session weights, six deterministic signal mixtures,
answer-bearing and temporal weights, and small duplicate, aspect-coverage,
and repeated-session adjustments. It chooses weights on development cases
only, then evaluates that one configuration on held-out cases.

Held-out results for the coarse-grid lowest-last-gold-rank baseline are:

| Benchmark | Evaluable queries | Every@4 | Every@8 | Every@12 | Every@16 | Every@20 | Every@24 | Mean notes to all | Mean excess | Concentration |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ATANT | 1,306 | 81.78% | 83.15% | 83.15% | 83.15% | 83.15% | 83.15% | 1.42 | 0.23 | 76.13% |
| LoCoMo | 893 | 60.69% | 70.55% | 74.58% | 77.72% | 80.07% | 81.52% | 28.36 | 26.93 | 49.11% |
| LongMemEval oracle | 327 | 65.14% | 88.69% | 94.19% | 96.02% | 97.55% | 99.08% | 4.40 | 2.56 | 61.81% |
| LongMemEval S-cleaned | 324 | 60.19% | 81.48% | 88.58% | 91.05% | 92.28% | 94.44% | 7.03 | 5.13 | 57.89% |

`Mean notes to all` and `Mean excess` are conditional on all gold notes being
reachable in the filtered candidate set. Every@k and concentration use every
evaluable query, assigning misses zero. This prevents a low mean from hiding
queries whose evidence was removed before ranking.

The held-out S-cleaned questions contain only 1–6 exact gold notes: 84.88%
need at most two and 93.52% need at most three. Therefore Every@20 and
Every@24 are high-recall diagnostics, not realistic evidence requirements.
See `ranking.md` and `gold_note_counts_by_question_type.csv` for the complete
question-type distribution.

### Experiment 5G: complete-note answering — full Qwen top-12 evaluation complete

**Runner:** [`experiments/answer_ranked.py`](experiments/answer_ranked.py)

Freeze the selected Qwen3-small ranking and answer the same completed
LongMemEval-S-cleaned cases at 2,048, 4,096, 8,192, and 12,288 body tokens.
Generated tag headings are excluded from both the reader prompt and budget
accounting. Notes remain atomic; the packer never cuts a note in the middle.
The optional `--max-notes` argument supports fixed-count analyses under the
same hard token cap.

The reader is GPT-4.1-mini with the LongMemEval Chain-of-Note prompt,
temperature zero, and an 800-token output allowance. The judge is the official
binary GPT-4o prompt. The append-only response cache makes interrupted runs
resumable. Before any API request, the shared UTC ledger conservatively
reserves the estimated small- and large-model tokens and rejects a batch that
could cross the daily complimentary limits.

Example:

```bash
.venv/bin/python -m \
  src.evaluations.tag_graph.retrieval.experiments.answer_ranked \
  --ranking artifacts/evaluation_results/reviewer_full/qwen3-small/ranking_exact_evidence/selected_per_query.csv \
  --ranking-benchmark longmemeval_s_cleaned \
  --corpus-root data/four_pass_ingestion/relation_hierarchy_v1/longmemeval/longmemeval_s_cleaned/tag_graph/openai/qwen3-small \
  --output-dir artifacts/evaluation_results/reviewer_full/qwen3-small/ranking_exact_evidence/answering_body_whole_4096 \
  --token-budget 4096
```

Report official accuracy and actual tokens overall and by question type. Also
report mean notes, body tokens, reader prompt tokens, reader completion tokens,
and judge tokens. The paper comparison workspace is
[`paper/TAGGRAPH_NAACL_2027/METHOD_COMPARISON.md`](../../../../../paper/TAGGRAPH_NAACL_2027/METHOD_COMPARISON.md).

The pinned 31-case paired pilot reaches 77.42%, 80.65%, 80.65%, and 87.10%
official accuracy at 2K, 4K, 8K, and 12K body tokens. Mean reader totals are
2.81K, 5.18K, 9.89K, and 14.61K tokens. Every 12K error is multi-session, and
all annotated evidence notes are present at 12K for every answerable pilot
case. See `answer_ranked.md` for question-type results, manifest hash, failure
interpretation, and daily ledger totals.

The subsequent fixed-count run evaluates all 325 exact-evidence held-out
Qwen3-small S-cleaned queries in the corrected frozen evaluation export. Top
12 complete notes reaches **84.62%** official answer accuracy with 5,908 mean
note-body tokens. Every annotated gold note is in the top 12 for 89.23% of
queries. Conditional accuracy is 92.76% when every gold note is present and
17.24% when only part of the gold set is present. The complete result and
question-type breakdown are in `answer_ranked.md`. Gemma answering and the
remaining fixed-count/token-budget operating points remain pending.

The secondary all-500 descriptive run reaches **85.40%** official answer
accuracy (427/500). On the 479 questions with exact positive evidence-note
labels it reaches 85.39% (409/479); on the 21 abstention/no-positive-label
questions it reaches 85.71% (18/21). The 325-query held-out result above
remains the primary inferential result because the all-500 number also includes
development cases. The all-500 artifact reuses the exact 650 cached reader and
judge responses from those 325 questions and makes only the 175 missing
reader/judge pairs.

A paired compatibility ablation reruns the submission-era TagGraph-Stopwords
ranker on the same current corpus and the original common subset of 324
queries. The current Experiment 5
ranker improves MRR@12 from 0.5310 to 0.7760 and every-gold@12 from 70.68% to
89.20%. On all 324 paired answers, accuracy improves from 74.69% to 84.57%
with the same GPT-4.1-mini reader, official GPT-4o judge, top-12 ceiling, and
essentially the same body tokens. Paired outcomes favor the current ranker 42
to 10 (`p=0.0000091`). This is a ranking-method ablation rather than an exact
reproduction of the older 499-question submission diagnostic. Commands,
caveats, and per-type results are in `answer_ranked.md`; the compatibility exporter is
[`experiments/submission_stopwords_ranking.py`](experiments/submission_stopwords_ranking.py).

## Paper scope for the current submission

Experiments 1–6 are the intended submission scope. Experiment 6 requires a
fresh run against the corrected Experiment 5 baseline before its numbers can
enter the paper. The paper treats the graph as a
structured candidate index: direct hierarchical tags, 5W-facet recovery, and
bounded parent/child/sibling traversal are evaluated in Experiments 2–4.
Experiment 5 evaluates ranking and context packing over the frozen candidate
pipeline. We report the full metric set, including every-gold coverage,
recall, MRR, Hit@k, candidate counts, and latency. A macro average does not
hide a benchmark below the target threshold.

Experiment 6 tests whether graph evidence improves the final note order. Later
filter-ranking interaction studies remain follow-up work.

## Experiment 6: graph ranking methods — runner ready, full rerun pending

**Runner:** [`experiments/ranking_methods.py`](experiments/ranking_methods.py)

**Report:** [`experiments/ranking_methods.md`](experiments/ranking_methods.md)

**Status:** The runner now consumes the exact frozen Experiment 3 note
candidates, reproduces the corrected Experiment 5 score, uses body-only token
accounting, and selects by final-gold-note rank. Existing result shards used
the superseded session filter and remain historical diagnostics.

**Question:** Which graph ranking mechanisms improve on the selected ranking
configuration from Experiment 5?

Experiment 6 evaluates graph evidence at the individual-note level using the
same fixed candidate set, MiniLM representation, note cutoffs, and token
budgets as Experiment 5. The runner exactly reproduces Experiment 5's selected
non-graph score before adding graph evidence. This isolates ranking changes
from filtering changes.

The 73-condition sweep covers localized TagGraph scoring, TF-IDF variants,
recency and specificity ablations, branch caps, adaptive diffusion, graph-only
ranking, reciprocal-rank fusion, and graph weights of 5%, 10%, 25%, and 50%.
Controlled relation ablations compare direct matches, ancestors, descendants,
and siblings. Configuration selection uses the corrected Experiment 5
development objective: preserve every-exact-note candidate reachability, then
minimize mean final-gold rank and multi-gold final rank, with Every@4,
Every@8, Every@12, and concentration as tie breakers. ATANT remains a
separate answer-marker Hit@k diagnostic.

The adaptive condition here is a static personalized PageRank-style random
walk over the graph already built for one case. It does not update weights
from prior simulated retrieval outcomes. Chronological graph growth and
feedback remain Experiment 8.

Run:

```bash
.venv/bin/python -m src.evaluations.tag_graph.retrieval.experiments.ranking_methods \
  --benchmark atant --benchmark locomo --benchmark longmemeval --benchmark longmemeval_s_cleaned \
  --ingestion-model qwen3-small \
  --corpus-version main \
  --corpus-root data/four_pass_ingestion/relation_hierarchy_v1 \
  --experiment5-selection artifacts/evaluation_results/reviewer_full/qwen3-small/ranking/selected.json \
  --candidate-results artifacts/evaluation_results/reviewer_full/qwen3-small/tag_text_fusion/every/channel_candidates.csv \
  --candidate-condition tags_gated_facet \
  --output-dir artifacts/evaluation_results/reviewer_full/qwen3-small/ranking_methods
```

Primary outputs are `summary.csv`, note-level `per_query.csv`, development
selection, graph diagnostics, the selected configuration, and run metadata.
The historical session-level diagnostic is preserved in
`ranking_methods_session.py` and `ranking_methods_session.md`.

**Historical Qwen-only preliminary result (rerun required):** Development selects a 5% localized graph contribution
with sibling propagation disabled. On held-out LoCoMo, exact-source coverage
within 2,048 tokens rises from 88.91% to 89.47%, a net gain of five queries;
coverage within 4,096 tokens rises from 93.17% to 93.39%. ATANT and LongMemEval
oracle are unchanged at these budgets. Macro 2,048-token coverage rises from
95.62% to 95.80%.

Relation ablations show that direct graph matches provide most of the gain and
descendant propagation adds the final recovery. Ancestors are neutral and
siblings introduce distracting notes. Larger graph weights reduce performance,
so the graph works best as a small correction to the stronger Experiment 5
semantic hybrid. The selected localized graph adds 26.8 ms per LoCoMo query;
adaptive diffusion is stronger by itself but adds 126.3 ms and was not selected
on development. The graph gain is real but does not close LoCoMo's remaining
gap to 95%. Filtering and context-packing interactions remain follow-up work.

## Experiment 7: filtering, ranking, and context packing (follow-up paper)

**Runner:** [`experiments/filter_rank_interaction.py`](experiments/filter_rank_interaction.py)

**Report:** [`experiments/filter_rank_interaction.md`](experiments/filter_rank_interaction.md)

**Question:** Can a smaller candidate set improve ranking enough to compensate
for its lower recall ceiling, which session diversity policy works best, and
how should the selected notes be packed into a fixed context budget?

The completed 200-pipeline sweep crosses eight filters, five rankers, and five
packing policies. Filtering conditions are:

- tag only, body only, and tag-plus-body;
- the frozen empty-only 5W fallback;
- one-hop sibling expansion and the capped hierarchy condition from
  Experiment 4; and
- adaptive graph's native candidate selection as a separate end-to-end
  comparator.

Ranking conditions are:

- BM25 and whole-note MiniLM controls;
- the selected Experiment 5 semantic hybrid;
- the selected Experiment 6 localized-graph hybrid; and
- the Experiment 5 hybrid with 5% adaptive diffusion.

Packing conditions are:

- flat top-ranked notes;
- a session-diverse round robin;
- a soft repeated-session penalty;
- one-note and two-note hard session caps; and
- 512, 1,024, 2,048, and 4,096 downstream-token budgets.

For every valid filter-ranker pair, report:

- filtering survival before ranking;
- unconditional top-k metrics;
- top-k metrics conditional on gold survival;
- exact-source note metrics and explicitly labeled session diagnostics;
- packed notes, distinct sessions, token use, redundancy, and runtime; and
- paired query-level changes against the all-candidate ranker.

The saved outputs include the Pareto frontier between retained candidates,
evidence coverage, and runtime. Selection does not use MRR alone: a
configuration can improve the first gold rank while discarding another source
needed for a multi-source answer.

Run:

```bash
.venv/bin/python -m src.evaluations.tag_graph.retrieval.experiments.filter_rank_interaction \
  --benchmark atant --benchmark locomo --benchmark longmemeval --benchmark longmemeval_s_cleaned \
  --ingestion-model qwen3-small \
  --corpus-version main \
  --experiment5-selection artifacts/evaluation_results/reviewer_full/qwen3-small/ranking/selected.json \
  --experiment6-selection artifacts/evaluation_results/reviewer_full/qwen3-small/ranking_methods/selected.json \
  --output-dir artifacts/evaluation_results/relation_hierarchy_v1/experiments/qwen3-small/filter_rank_interaction
```

**Historical Qwen-only preliminary result (rerun required):** Development selects all indexed notes, the Experiment 6
semantic hybrid with a 5% localized graph contribution, and flat score-order
packing. Held-out macro any-gold coverage within 2,048 tokens rises from 95.80%
for the frozen Experiment 6 pipeline to 96.49%; query-weighted coverage rises
from 95.24% to 96.30%. ATANT reaches 100%, LongMemEval oracle remains 100%,
and LoCoMo remains 89.47% at 2,048 tokens and 93.39% at 4,096 tokens.

The current filter retains 517.25 of 519.20 LoCoMo notes on average, so it does
not materially reduce that search space. Hard session caps and session-diverse
packing sharply reduce LoCoMo coverage because several useful notes often come
from the same session. Flat packing remains selected. These results meet the
cross-benchmark retrieval-coverage target but leave LoCoMo below 90% at the
primary budget.

## Experiment 8: chronological graph growth and adaptive feedback

**Planned runner:** `experiments/adaptive_graph_replay.py`

**Planned report:** `experiments/adaptive_graph_replay.md`

**Question:** Can a graph that grows with the conversation and learns which
notes and paths helped prior responses improve later retrieval?

This experiment is distinct from Experiment 6's per-query adaptive random
walk. Replay each benchmark case chronologically as if no session had happened
yet. The default leakage-safe protocol is:

1. start with an empty graph;
2. process source sessions in recorded order;
3. before each user prompt, retrieve only from completed earlier sessions;
4. observe the recorded assistant response after retrieval;
5. estimate which retrieved notes, activated nodes, and traversed edges were
   useful for that response;
6. update bounded usefulness weights and apply configured decay;
7. after the current session finishes, add its notes, tags, entities, and
   relations to the graph; and
8. after the historical replay, evaluate the benchmark questions without
   updating from their gold answers.

If every note has reliable source-turn support, add a separate turn-causal
condition that reveals a note immediately after its last supporting source
message. Never expose a note before all text used to create it has occurred.

### Experiment 8A: graph growth without feedback

Compare the final static graph with a causally growing graph whose weights are
uniform. This isolates effects from graph availability and prevents future
sessions from influencing earlier simulated prompts.

### Experiment 8B: usefulness feedback

Compare post-response signals that do not add retrieval latency:

- embedding similarity between each retrieved note and the response;
- similarity to the combined user prompt and response;
- entity, date, and fact overlap;
- a pinned local support or entailment scorer; and
- a development-selected fusion of those signals.

Short generic responses can make response-only similarity misleading, so save
the individual feedback components and confidence. Treat the recorded reply
as weak behavioral evidence rather than a gold citation.

### Experiment 8C: adaptive weights and graph propagation

Test separate and combined updates for:

- note usefulness;
- node usefulness;
- typed edge usefulness;
- query-to-node associations;
- path usefulness; and
- session usefulness.

Compare cumulative counts, exponential moving averages, Bayesian confidence,
decay, capped priors, and negative or neutral feedback. Include exploration or
a bounded adaptive contribution so early retrieval mistakes cannot create a
self-reinforcing popularity loop.

Use learned weights through direct score fusion, personalized PageRank, or
query-seeded spreading activation. Report learning curves over replay time,
stability across session order where order is not semantically fixed, and the
additional offline update cost.

### Experiment 8D: leakage-free final evaluation

The final QA queries may read the graph and weights learned from historical
conversation replay. Their annotations, answers, and retrieval outcomes may
not update weights before they are scored. Use development histories to
select feedback and update rules, then freeze them for held-out histories.

Compare:

1. static graph with uniform weights;
2. growing graph with uniform weights;
3. growing graph with usage counts;
4. similarity-feedback weights;
5. support-feedback weights;
6. decay and negative-feedback variants; and
7. personalized graph propagation using the learned weights.

Planned command:

```bash
.venv/bin/python -m src.evaluations.tag_graph.retrieval.experiments.adaptive_graph_replay \
  --benchmark locomo --benchmark atant --benchmark longmemeval --benchmark longmemeval_s_cleaned \
  --corpus-version main \
  --retrieval-config PATH_TO_EXPERIMENT_7_SELECTION \
  --output-dir artifacts/evaluation_results/relation_hierarchy_v1/experiments/adaptive_graph_replay
```

Primary outputs are replay learning curves, adaptive-component ablations,
final note and token-budget retrieval metrics, and paired case analyses.

## Experiment 9: robustness and generalization

**Placeholder:** `experiments/robustness.py`

**Question:** Does an apparent improvement survive changes in benchmark,
query type, corpus size, and evaluation split?

Evaluate selected configurations across:

- LoCoMo, ATANT, and LongMemEval oracle where the task is meaningful;
- LongMemEval-S-cleaned after its role-aware ingestion corpus is complete;
- ATANT core and every stress split;
- single-source and multi-source questions;
- temporal, factual, preference, causal, and compositional question groups;
- short and long histories;
- common and rare tag branches;
- multiple deterministic development splits or bootstrap resamples; and
- controlled removal of tag or body evidence to test channel dependence.

If later corpora use another extraction model or ingestion policy, compare
them as separate corpus conditions rather than silently mixing them into a
retrieval sweep.

Planned command:

```bash
.venv/bin/python -m src.evaluations.tag_graph.retrieval.experiments.robustness \
  --benchmark locomo --benchmark atant --benchmark longmemeval --benchmark longmemeval_s_cleaned \
  --corpus-version main \
  --config PATH_TO_SELECTED_CONFIG \
  --output-dir artifacts/evaluation_results/relation_hierarchy_v1/experiments/robustness
```

## Experiment 10: failure and recovery analysis

**Runner:** [`experiments/failure_analysis.py`](experiments/failure_analysis.py)

**Report:** [`experiments/failure_analysis.md`](experiments/failure_analysis.md)

**Question:** Why does each configuration gain or lose particular queries?

The implemented analysis consumes the selected Experiment 7 per-query output
and diagnoses its 94 held-out LoCoMo misses at the 2,048-token budget. It
reproduces the selected first-gold rank before measuring:

- recovery at 4,096 tokens and the first-gold rank band;
- gold-note size and query-to-gold lexical overlap;
- semantic, deterministic, graph, and fused first-gold ranks;
- graph coverage of gold notes and its change to final rank;
- multi-note, multi-session, temporal, and question-only flags; and
- miss rates using the full denominator for each LoCoMo question type.

This analysis should consume saved per-query outputs. It must not rerun
retrieval with hand-edited rules chosen from final-test failures.

Run:

```bash
.venv/bin/python -m src.evaluations.tag_graph.retrieval.experiments.failure_analysis \
  --ingestion-model qwen3-small \
  --corpus-version main \
  --output-dir artifacts/evaluation_results/relation_hierarchy_v1/experiments/qwen3-small/failure_analysis
```

**Historical Qwen-only preliminary result (rerun required):** All 94 misses have their annotated gold notes in the
indexed corpus and use an all-notes candidate ceiling, so filtering and source
availability are not the cause. Thirty-five are recovered by 4,096 tokens;
59 remain absent. Ninety-two place the first gold below rank 20, and 50 place
it below rank 50. No gold note exceeds 238 proxy tokens and no miss contains
only question-like gold notes. Type 3 has the largest miss rate at 32.43%.
The graph improves 23 residual ranks and worsens 46, conditional on this
failure-only subset; Experiment 6 remains net positive across all queries.
See `failure_analysis.md` for examples and interpretation.

## Experiment 11: frozen end-to-end confirmation

**Runner:** shared [`../../evaluate_benchmark.py`](../../evaluate_benchmark.py)
answer evaluation, applied to the frozen configurations produced earlier.

**Question:** After all configurations are frozen, do the paper's retrieval
gains and answer gains hold on the untouched evaluation queries?

Compare:

- the current end-to-end pipeline;
- the selected retrieval configuration;
- all indexed evidence as a context-size control;
- oracle evidence as an answer-generation ceiling; and
- several top-k context budgets.

Report each benchmark's native `answer_score`, retrieval metrics for the same
queries, context size, latency, and model-call cost. This is a final held-out
confirmation and robustness table. It repeats the downstream measurements
already attached to Experiments 5–10; it never selects or retunes a retrieval
configuration. The benchmark prompts, output limits, scorers, and CLI example
are frozen in [`../../README.md`](../../README.md#downstream-answer-protocols).

## Implementation order without evidentiary priority

The experiments have equal standing when interpreting results, but some need
outputs from earlier modules. A practical implementation order is:

1. gold-source and answer-presence audit;
2. query-to-tag matching, including normalization and tag-selection sweeps;
3. tag and note-text candidate fusion;
4. hierarchy expansion;
5. ranking rerun: preserve the completed session baseline, then implement
   per-note embeddings, note/session/hybrid selection, temporal and
   answer-bearing signals, and consolidated weight selection;
6. freeze and report Experiments 1–5 for the current submission;
7. in follow-up work, run graph ranking mechanisms and ablations against the
   frozen Experiment 5 selection;
8. test filtering, packing, and chronological adaptive feedback;
9. robustness and generalization;
10. failure and recovery analysis; and
11. frozen end-to-end confirmation on untouched evaluation queries.

This ordering represents software dependencies only. It does not reserve
main-paper or appendix status for any experiment. The results should determine
the eventual paper structure.
