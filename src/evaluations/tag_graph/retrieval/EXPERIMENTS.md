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
- LongMemEval-S-cleaned, restricted to 490 completed Qwen3-small cases or 423
  completed Gemma cases, depending on the corpus condition.

Partial LongMemEval-S-cleaned case directories are excluded before split
assignment and percentage calculation. Percentages therefore use 490 as the
Qwen3-small denominator and 423 as the Gemma denominator. The exact included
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
  --experiments 1 2 3 4 5 6 \
  --ingestion-model qwen3-small \
  --ingestion-model gemma \
  --benchmark atant --benchmark locomo \
  --benchmark longmemeval --benchmark longmemeval_s_cleaned \
  --output-root artifacts/evaluation_results/reviewer_full
```

The runner writes `qwen3-small/<experiment>/` and `gemma/<experiment>/`.
Experiment 5 selects separately within each model. Experiment 6 then reads
that same model's `ranking/selected.json` and measures graph-only ranking and
graph fusion without changing the candidate filter. The same grids, split
rule, primary metric, and tie breakers are used for both models.

The canonical Experiment 5 report contains the verified Qwen3-small result on
all four benchmarks, including all 490 completed LongMemEval-S-cleaned cases.
Gemma is an independent model condition and remains pending. Historical
supporting-runner paragraphs are labeled explicitly and should not be confused
with the canonical Experiment 5 result.

### Paper-use status

The experimental design through Experiment 6 is frozen for the current paper:
questions, conditions, metrics, denominators, selection rules, commands, and
output contracts are ready to cite. Experiments 1–4 have their final two-model
results. Experiment 5 has a verified Qwen3-small result; its Gemma condition is
pending. Experiment 6 has verified Qwen3-small ATANT, LoCoMo, and LongMemEval
oracle shards, but its Qwen3-small S-cleaned shard and independent Gemma sweep
remain pending. Do not treat the incomplete Experiment 6 selection as final.

## Experiment index

| Experiment | Status | Public runner | Report |
| --- | --- | --- | --- |
| 1. Gold-source and answer presence | Complete; final two-model result | [`source_coverage.py`](experiments/source_coverage.py) | [`source_coverage.md`](experiments/source_coverage.md) |
| 2. Query-to-tag matching | Complete; final two-model result | [`query_to_tag_matching.py`](experiments/query_to_tag_matching.py) | [`query_to_tag_matching.md`](experiments/query_to_tag_matching.md) |
| 3. Tag and note-text candidate fusion | Complete; final two-model result | [`tag_text_fusion.py`](experiments/tag_text_fusion.py) | [`tag_text_fusion.md`](experiments/tag_text_fusion.md) |
| 4. Hierarchy expansion | Complete; final two-model result | [`hierarchy_expansion.py`](experiments/hierarchy_expansion.py) | [`hierarchy_expansion.md`](experiments/hierarchy_expansion.md) |
| 5. Ranking units, representations, signals, and weights | Qwen3-small verified; Gemma pending | [`ranking.py`](experiments/ranking.py) | [`ranking.md`](experiments/ranking.md) |
| 6. Graph ranking methods | Qwen3-small ATANT/LoCoMo/oracle verified; S-cleaned and Gemma pending | [`ranking_methods.py`](experiments/ranking_methods.py) | [`ranking_methods.md`](experiments/ranking_methods.md) |
| 7. Filtering, ranking, and context packing | Deferred to follow-up paper; historical runner retained | [`filter_rank_interaction.py`](experiments/filter_rank_interaction.py) | [`filter_rank_interaction.md`](experiments/filter_rank_interaction.md) |
| 8. Chronological graph growth and adaptive feedback | Planned | `adaptive_graph_replay.py` | `adaptive_graph_replay.md` |
| 9. Robustness and generalization | Planned | [`robustness.py`](experiments/robustness.py) | `robustness.md` |
| 10. Failure and recovery analysis | Implemented | [`failure_analysis.py`](experiments/failure_analysis.py) | [`failure_analysis.md`](experiments/failure_analysis.md) |
| 11. Downstream answer utility | Planned | [`downstream_utility.py`](experiments/downstream_utility.py) | `downstream_utility.md` |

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
9. whether graph evidence improves note ranking and evidence grouping;
10. how filtering, ranking, and context packing interact at a fixed token
    budget; and
11. whether graph weights learned during chronological replay improve later
    retrieval.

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

- Run the complete candidate and weight sweep independently for Qwen3-small
  and Gemma.
- Select one configuration for each ingestion model using only that model's
  development histories, then evaluate it on that model's held-out histories.
- Use the same configuration grid, deterministic split rule, selection
  objective, and tie breakers for both models. This keeps the procedures
  comparable while allowing the notes and hierarchy produced by each model to
  favor different retrieval settings.
- Report both selected configurations, even when they differ. Never present a
  Qwen-selected configuration as the selected Gemma result or average the two
  models before showing their individual results.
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

### Context-budget measurements

Final retrieval comparisons use downstream-token budgets rather than only a
fixed result count. At minimum, report results at 512, 1,024, 2,048, and 4,096
tokens using the answer model's tokenizer. For each budget record:

- at least one gold note present and mean gold-note recall;
- notes packed and distinct source sessions represented;
- tokens consumed and unused budget;
- repeated-note and repeated-session rates;
- context assembly time; and
- downstream answer accuracy when that stage is enabled.

Keep note cutoffs at 5, 10, and 20 for comparability. Do not hard-limit the
result to one note per session: the preliminary audit found that this can
remove the exact supporting note. Test soft diversity and redundancy costs
instead.

The four budgets serve different purposes:

- **512 tokens** is a deliberately tight condition. It tests whether ranking
  puts a small amount of highly useful evidence first.
- **1,024 tokens** represents a compact retrieval allocation suitable when
  the answer prompt must reserve most of its context for instructions and the
  current conversation.
- **2,048 tokens** is the primary selection budget. It is large enough to hold
  several concise notes while still forcing ranking and redundancy decisions.
- **4,096 tokens** is the larger-context robustness condition. A large gain
  from 2,048 to 4,096 suggests that useful evidence is retrieved but ordered
  too late; little gain suggests a filtering, coverage, or ingestion problem.

These are retrieval-context allocations, not claims about a model's maximum
context window. Powers of two make the coverage-versus-budget curve easy to
compare and bracket a practical range from very constrained to moderately
generous. The current implementation counts untruncated wordpieces with the
pinned MiniLM tokenizer and must label those values **proxy tokens**. Before
the final downstream-answer tables are frozen, recount the same packed text
with the selected answer model's tokenizer and record that tokenizer and
revision. Ranking order does not change during this recount, although notes
near a budget boundary may move in or out of the packed context.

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
indexed notes, and sessions. For ATANT it checks both the benchmark's strict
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
evidence for all 1,835 ATANT questions and every valid LoCoMo evidence source.
All 500 LongMemEval-oracle gold session IDs and every gold session ID among the
completed S-cleaned populations (490 Qwen3-small and 423 Gemma) are
represented. All current LongMemEval manifests record the corrected
`role_aware_messages_v2` identity. Four LoCoMo questions have no evidence IDs,
and three others contain one invalid extra ID. See the paired report for the
exact scope, strict-marker diagnostics, and reviewed cases.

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

The existing full-pipeline baseline can currently be reproduced with:

```bash
.venv/bin/python -m src.evaluations.run_relation_hierarchy_retrieval \
  --benchmark locomo --benchmark atant --benchmark longmemeval --benchmark longmemeval_s_cleaned \
  --method taggraph_localized \
  --method taggraph_localized_tfidf \
  --method taggraph_diffusion
```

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
should be selected, and how many notes or sessions do they reach?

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
  and
- fixed tag budgets of 1, 3, 5, 10, 20, and 50.

The primary filtering comparison uses every positively matching tag, with no
fixed tag-count limit. Fixed budgets remain secondary diagnostics showing how
coverage changes when the matched set is truncated. For lexical and WordNet
matching, “positive” means that at least one normalized query form intersects
the tag. A future dense matcher will require a pinned similarity threshold to
define a positive match because dense similarity assigns a score to every tag.

The current WordNet conditions provide limited semantic aliases, such as
`partner` and `spouse`. They are not dense semantic similarity. Whole-path and
per-level dense tag matching is outside the current paper scope. Experiment 5
instead evaluates the pinned MiniLM model over every note's tag paths, body,
and their combination.

Both sweeps are tag-only, use no post-selection hierarchy expansion, and do no
downstream candidate ranking. They evaluate notes for ATANT and source
sessions for LoCoMo and LongMemEval oracle. The same method is applied to all
three benchmarks; only the evaluation unit and gold labels differ.

The primary objective at this stage is gold survival relative to the
available-evidence ceiling established by Experiment 1. Tag budgets are used
to trace the tradeoff between survival and candidate count; a small budget is
not considered successful merely because it removes many candidates. Compare
candidate sizes only after checking at-least-one, every-gold, and mean gold
recall.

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
directories with complete per-query results.

## Experiment 3: tag and note-text candidate fusion

**Runner:** [`experiments/tag_text_fusion.py`](experiments/tag_text_fusion.py)

**Report:** [`experiments/tag_text_fusion.md`](experiments/tag_text_fusion.md)

**Question:** How should tag-derived and body-derived candidates be combined?

Compare:

- tag-only filtering;
- body-only filtering;
- their union;
- their intersection as a precision-oriented diagnostic;
- two-tier retrieval: tag candidates form the high-priority tier and body
  matching supplies otherwise missed candidates;
- adaptive body fallback only when tag coverage or tag confidence is low;
- 5W facet fallback when direct tag and body matching returns too few
  candidates;
- thresholds based on overlap count or normalized channel score.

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
  --output-dir artifacts/evaluation_results/reviewer_full/qwen3-small/tag_text_fusion
```

**Historical Qwen-only preliminary decision (rerun required):** Carry the one-word two-tier union with empty-only 5W
fallback into ranking. It reaches 97.98% any-gold coverage on ATANT with 2.490
notes per query on average, while remaining neutral on LoCoMo and LongMemEval
oracle. Broader 5W expansion is retained only as a coverage ceiling because it
substantially enlarges ATANT candidate sets.

## Experiment 4: hierarchy expansion

**Runner:** [`experiments/hierarchy_expansion.py`](experiments/hierarchy_expansion.py)

**Report:** [`experiments/hierarchy_expansion.md`](experiments/hierarchy_expansion.md)

**Question:** After a query matches a tag, which graph relatives add useful
evidence at an acceptable candidate cost?

The implemented comparison starts from Experiment 3's frozen two-tier filter
with empty-only 5W fallback, then compares:

- the matched tag only;
- parent expansion;
- parent and grandparent expansion;
- child or descendant expansion;
- sibling expansion through a shared parent;
- frequency gates that prevent broad nodes from expanding everywhere;
- maximum sessions or notes contributed by one branch; and
- a gate that expands only when the frozen filter returned at most one
  candidate.

Report results by matched hierarchy level and branch frequency. This reveals
whether a gain comes from meaningful structure or a very broad parent that
behaves like an almost-global match.

Run:

```bash
.venv/bin/python -m src.evaluations.tag_graph.retrieval.experiments.hierarchy_expansion \
  --benchmark atant --benchmark locomo --benchmark longmemeval --benchmark longmemeval_s_cleaned \
  --ingestion-model qwen3-small \
  --corpus-version main \
  --output-dir artifacts/evaluation_results/reviewer_full/qwen3-small/hierarchy_expansion
```

**Historical Qwen-only preliminary result (rerun required):** One-hop sibling expansion raises ATANT any-gold survival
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
configuration. Graph-specific rankers and graph ablations remain in
Experiment 6.

The completed phase was designed around gold source sessions. For LoCoMo it
concatenates the notes from each source session and gives that session one
rank. Its MRR is therefore a session-selection diagnostic. It does not measure
the order of the individual notes eventually sent to an answer model.

### Experiment 5A: basic deterministic signals — implemented; joint rerun pending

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

### Experiment 5B: additional structured signals — implemented; joint rerun pending

The fixed-candidate runner adds deterministic signals for capitalized entity
terms, explicit dates, distance between matching concepts, planned/completed/
canceled/denied/hypothetical status agreement, and newer evidence that appears
to update a current state. It also evaluates duplicate penalties during
top-five selection. Every raw and normalized component is recorded in
`candidate_scores.csv`, and each structured component has a direct removal
test from the selected score.

These are auditable surface-text heuristics rather than model-based named
entity or semantic scores. Hierarchy distance and branch size do not apply to
the frozen Experiment 3 candidates. They remain part of Experiment 6D, which
will test graph evidence in note ranking using the optional Experiment 4
hierarchy expansion.

### Experiment 5C: systematic weight selection — implemented; joint rerun pending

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
aggregate level. Carry the selected structured score into Experiment 6 as the
main interpretable session-level baseline. Experiment 5D will determine which
parts remain useful when individual notes are the retrieval unit.

### Experiment 5N: neural session-ranking diagnostic — implemented; joint rerun pending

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

### Experiment 5D: retrieval unit and embedding representation — Qwen3-small verified; Gemma pending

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
  --benchmark locomo --benchmark atant --benchmark longmemeval --benchmark longmemeval_s_cleaned \
  --ingestion-model qwen3-small \
  --corpus-version main \
  --output-dir artifacts/evaluation_results/reviewer_full/qwen3-small/ranking
```

Primary outputs are a retrieval-unit comparison, a tag-versus-body embedding
ablation, truncation statistics, coverage-versus-token curves, and latency.

### Experiment 5E: consolidated ranking selection and explicit results — implemented; joint rerun pending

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
gained and lost. The selected Experiment 5 configuration becomes the non-graph
baseline for Experiment 6.

**Historical Qwen-only preliminary result (rerun required):** Development selection chooses a note-level score with
50% deterministic evidence and 50% MiniLM similarity over the note's tag
paths and body, followed by a 50% prior from the best-scoring note in the same
source session. On held-out LoCoMo it raises exact-source Hit@5 from 64.39% to
74.58% and coverage within 2,048 proxy tokens from 78.95% to 88.91% relative
to deterministic note ranking. Coverage reaches 93.17% at 4,096 tokens. A
hard session-first order reaches only 77.38% at 2,048 tokens, and forced
session diversity reaches 60.13%; the session signal helps only as a soft
prior. The filter retains at least one gold note for every evaluable LoCoMo
query, so all 99 remaining 2,048-token misses are ranking or packing misses.
See `ranking.md` for the complete 93-condition sweep, benchmark tables,
latency, truncation, and question-type analysis.

## Paper scope after Experiment 6

Experiments 1–6 are the submission scope. The stopping rule is evaluated for
Qwen3-small and Gemma separately: if the development-selected Experiment 6
configuration has held-out exact-source context coverage above 90% at 2,048
proxy tokens for every primary benchmark, the paper stops there. The frozen
Experiment 5 baseline remains an Experiment 6 condition, so graph evidence may
be neutral rather than being forced into the selected score. We still report
the full metric set, including every-gold coverage, recall, MRR, Hit@k,
candidate counts, and latency. A macro average above 90% does not hide a
benchmark below the threshold.

Experiment 6 is included because it directly tests the paper's graph-ranking
claim against the frozen Experiment 5 baseline. Experiment 7 remains useful
follow-up work for filter-ranking and context-packing interactions, but it is
excluded from the canonical reviewer command.

## Experiment 6: graph ranking methods

**Runner:** [`experiments/ranking_methods.py`](experiments/ranking_methods.py)

**Report:** [`experiments/ranking_methods.md`](experiments/ranking_methods.md)

**Question:** Which graph ranking mechanisms improve on the selected
non-graph ranking configuration from Experiment 5?

Experiment 6 evaluates graph evidence at the individual-note level using the
same fixed candidate set, MiniLM representation, note cutoffs, and token
budgets as Experiment 5. The runner exactly reproduces Experiment 5's selected
non-graph score before adding graph evidence. This isolates ranking changes
from filtering changes.

The 73-condition sweep covers localized TagGraph scoring, TF-IDF variants,
recency and specificity ablations, branch caps, adaptive diffusion, graph-only
ranking, reciprocal-rank fusion, and graph weights of 5%, 10%, 25%, and 50%.
Controlled relation ablations compare direct matches, ancestors, descendants,
and siblings. Configuration selection uses the Experiment 5 development
objective in this order: context any-gold coverage at 2,048 proxy tokens,
context gold recall at 2,048, context every-gold coverage at 2,048, note
MRR@20, and note Hit@5.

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
  --experiment5-selection artifacts/evaluation_results/reviewer_full/qwen3-small/ranking/selected.json \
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

## Experiment 11: downstream answer utility

**Placeholder:** `experiments/downstream_utility.py`

**Question:** Do retrieval improvements produce better answers, and how much
retrieved context is actually useful to the answer model?

Only run this after candidate and ranking configurations have been selected
without answer-test feedback. Compare:

- the current end-to-end pipeline;
- the selected retrieval configuration;
- all indexed evidence as a context-size control;
- oracle evidence as an answer-generation ceiling; and
- several top-k context budgets.

Report benchmark answer metrics, retrieval metrics for the same queries,
context size, latency, and model-call cost. The purpose is to verify downstream
utility, not to retune retrieval on answer-test results.

Planned command:

```bash
.venv/bin/python -m src.evaluations.tag_graph.retrieval.experiments.downstream_utility \
  --benchmark locomo --benchmark atant --benchmark longmemeval --benchmark longmemeval_s_cleaned \
  --corpus-version main \
  --config PATH_TO_SELECTED_CONFIG \
  --output-dir artifacts/evaluation_results/relation_hierarchy_v1/experiments/downstream_utility
```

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
6. run graph ranking mechanisms and ablations against the frozen Experiment 5 selection;
7. freeze and report Experiments 1–6 for the current submission;
8. in follow-up work, test filtering, packing, and chronological adaptive
   feedback;
9. robustness and generalization;
10. failure and recovery analysis; and
11. downstream answer utility.

This ordering represents software dependencies only. It does not reserve
main-paper or appendix status for any experiment. The results should determine
the eventual paper structure.
