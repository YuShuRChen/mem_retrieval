# Experiment 4: tag hierarchy expansion

> **Result status:** Complete two-model, two-track note-level result. The
> historical lexical-filter result is retained below only for provenance.

> **Reporting scope:** The primary held-out tables retain the frozen
> four-benchmark selection with 490 complete Qwen S-Cleaned cases. The later
> full-500 Qwen S-Cleaned section is a confirmation of the graph-filtering
> conclusion, not a retroactive replacement selection.

> **Newer provisional Gemma rerun (2026-11-09):** The 487-case Experiment 4
> result is recorded in
> [`gemma_487_provisional_20261109.md`](gemma_487_provisional_20261109.md).
> No hierarchy expansion remains selected on either development objective.

Report date: 2026-10-13

**Paired runner:** `hierarchy_expansion.py`

## What this experiment tests

Experiment 3 found that dense tags already provide nearly all selected
filtering value. Body and 5W channels recover evidence but do not win the
development coverage-cost rule. Experiment 4 therefore does not inherit one
Experiment 3 configuration as an unquestioned fixed base. It isolates graph
expansion and then tests a small set of controlled combinations with the text
and facet recovery channels.

Hierarchy expansion still requires matched tags as graph seeds, so it
mechanically starts from the Experiment 2 tag match. Body and 5W filtering are
optional factors rather than mandatory predecessors. Both Experiment 2 tracks
are evaluated independently:

- **answerability first:** compact `selected_any.json` tag base;
- **completeness first:** broader `selected_every.json` tag base.

For example, if a query reaches `what:event/surprise_party`, sibling expansion
moves through the shared parent and adds notes under related child tags such as
`what:event/party_organizer`. Gold labels are inspected only after expansion.

## Revised comparison matrix

For each model and filtering track, compare:

| Candidate source | Purpose |
| --- | --- |
| Tags only | Experiment 2 control |
| Tags + body | Isolate lexical note-text recovery |
| Tags + gated 5W | Isolate facet recovery |
| Tags + graph relatives | Isolate hierarchy recovery |
| Tags + body + graph | Test whether body and structure recover different misses |
| Tags + gated 5W + graph | Test whether facet and structure are complementary |

The graph component within those configurations compares:

- no hierarchy expansion;
- notes attached directly to parents one or two levels above;
- one-hop sibling branches;
- one-hop and two-hop parent subtrees;
- descendants;
- a one-hop parent subtree capped at three related units; and
- one-hop parent-subtree expansion only when the base filter has at most one
  candidate.

Use the Experiment 3 one-term body channel and at-most-two 5W gate as the
controlled recovery settings. Unconditional 5W remains a coverage ceiling,
not a primary candidate generator, because it retained roughly 90% of
S-Cleaned notes.

## Selection and outputs

Experiment 4 records the complete sweep and a development-selected condition:

- highest any-gold coverage;
- highest every-gold coverage and mean recall;
- smallest candidate set within the coverage tolerance; and
- best configuration whose additional recoveries come from graph edges.

Report any-gold, every-gold, mean evidence recall, notes retained, notes added
by each source, and recoveries unique to body, 5W, and graph expansion. Freeze
the Pareto set before ranking and downstream answering. Those later stages may
select among it using development results; held-out answering results are for
final reporting only.

## Run

From the repository root:

```bash
.venv/bin/python tools/run_retrieval_paper_experiments.py \
  --experiments 4 \
  --ingestion-model qwen3-small \
  --ingestion-model gemma \
  --benchmark atant --benchmark locomo \
  --benchmark longmemeval --benchmark longmemeval_s_cleaned \
  --output-root artifacts/evaluation_results/reviewer_full
```

The command emits separate `any/` and `every/` tracks and the complete revised
comparison matrix. Results are written to
`artifacts/evaluation_results/reviewer_full/<model>/hierarchy_expansion/any/`
and `.../every/`.

## Current held-out results

The development selection chose `tags__none` for both objectives and both
ingestion models. In other words, body, gated 5W, and graph expansion did not
improve the development coverage-cost tradeoff enough to justify their added
notes. The tables below therefore report the exact-note filter inherited from
Experiment 2. `Kept` is the mean fraction of notes retained in each case.

### Answerability-first track

| Model | Benchmark | At least one gold | Every gold | Mean gold recall | Kept |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen3-small | ATANT | 99.46% | 96.62% | 98.48% | 73.42% |
| Qwen3-small | LoCoMo | 99.73% | 99.09% | 99.52% | 77.25% |
| Qwen3-small | LongMemEval oracle | 100.00% | 99.72% | 99.86% | 93.77% |
| Qwen3-small | LongMemEval-S-cleaned | 99.68% | 99.36% | 99.52% | 39.15% |
| Gemma | ATANT | 98.16% | 91.33% | 95.33% | 63.25% |
| Gemma | LoCoMo | 99.09% | 97.92% | 98.61% | 58.44% |
| Gemma | LongMemEval oracle | 99.44% | 99.44% | 99.44% | 86.74% |
| Gemma | LongMemEval-S-cleaned | 99.63% | 99.26% | 99.44% | 20.53% |

### Completeness-first track

| Model | Benchmark | At least one gold | Every gold | Mean gold recall | Kept |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen3-small | ATANT | 99.85% | 99.16% | 99.59% | 83.38% |
| Qwen3-small | LoCoMo | 99.89% | 99.63% | 99.79% | 83.50% |
| Qwen3-small | LongMemEval oracle | 100.00% | 100.00% | 100.00% | 97.43% |
| Qwen3-small | LongMemEval-S-cleaned | 100.00% | 100.00% | 100.00% | 63.61% |
| Gemma | ATANT | 100.00% | 99.69% | 99.87% | 92.19% |
| Gemma | LoCoMo | 99.73% | 99.25% | 99.58% | 84.44% |
| Gemma | LongMemEval oracle | 100.00% | 100.00% | 100.00% | 99.19% |
| Gemma | LongMemEval-S-cleaned | 100.00% | 100.00% | 100.00% | 81.92% |

Graph expansion does recover held-out queries for individual conditions. For
example, two-hop parent-subtree expansion recovers missing any-gold LoCoMo
queries and several missing secondary evidence notes. Those recoveries were
absent or too small on development, while the broader relations retained more
notes. The frozen selection rule therefore rejects graph expansion for the
current pipeline. This is a useful negative result: the dense tag filter has
already inherited descendant notes from matched prefixes, so explicit
descendant expansion is exactly redundant, and broader parent or sibling
relations have an unfavorable coverage-cost tradeoff.

Each track contains 4,811 Qwen queries or 4,744 Gemma queries. The totals use
490 completed Qwen S-cleaned cases and 423 completed Gemma cases; incomplete
cases are excluded.

## Previous lexical-filter results (superseded)

### ATANT result

One-hop siblings provide the strongest shared shallow-graph recovery. The
capped parent-subtree rule is a cheaper alternative. `Added` is the mean
number of candidates added to Experiment 3's filter.

| Model | Condition | At least one gold | Every gold | Mean gold recall | Mean candidates | Added | Corpus retained |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-small | No expansion | 97.98% | 83.27% | 89.57% | 2.49 | 0.00 | 39.87% |
| Qwen3-small | **One-hop siblings** | **98.26%** | **84.80%** | **90.56%** | 2.79 | 0.30 | 44.58% |
| Qwen3-small | Parent subtree, cap 3 | 98.20% | 84.36% | 90.26% | 2.67 | 0.18 | 42.78% |
| Gemma | No expansion | 98.26% | 83.60% | 89.83% | 2.55 | 0.00 | 40.79% |
| Gemma | **One-hop siblings** | **98.42%** | **84.20%** | **90.25%** | 2.70 | 0.15 | 43.19% |
| Gemma | Parent subtree, cap 3 | 98.31% | 83.87% | 90.02% | 2.63 | 0.08 | 42.15% |

One-hop sibling expansion recovers five Qwen and three Gemma queries that had
no gold candidate in Experiment 3. The recovered cases are structurally
related to an already matched tag, including party organizer and venue,
residence, session duration, and employment-outcome questions.

Two-hop parent subtrees are inconsistent across ingestion models. They recover
two Qwen and four Gemma ATANT misses while retaining 49.76% and 47.26% of the
corpus. They improve every-gold coverage but do not provide a better shared
coverage-cost tradeoff than shallow relations.

### Results on the other benchmarks

These benchmarks already have 100% at-least-one-gold coverage before hierarchy
expansion, so the useful question is whether graph expansion restores missing
secondary gold sessions and how much it enlarges the candidate set.

| Model | Benchmark | Condition | Every gold | Mean gold recall | Mean candidates | Corpus retained |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Qwen3-small | LoCoMo | No expansion | 99.95% | 99.97% | 27.61 | 99.64% |
| Qwen3-small | LoCoMo | One-hop siblings | 100.00% | 100.00% | 27.70 | 100.00% |
| Qwen3-small | LongMemEval oracle | No expansion | 99.00% | 99.56% | 1.89 | 99.56% |
| Qwen3-small | LongMemEval oracle | One-hop siblings | 99.80% | 99.90% | 1.89 | 99.90% |
| Qwen3-small | LongMemEval-S-cleaned | No expansion | 98.98% | 99.55% | 37.68 | 79.25% |
| Qwen3-small | LongMemEval-S-cleaned | One-hop siblings | 100.00% | 100.00% | 44.75 | 93.99% |
| Gemma | LoCoMo | No expansion | 100.00% | 100.00% | 27.61 | 99.63% |
| Gemma | LoCoMo | One-hop siblings | 100.00% | 100.00% | 27.65 | 99.77% |
| Gemma | LongMemEval oracle | No expansion | 99.20% | 99.66% | 1.89 | 99.66% |
| Gemma | LongMemEval oracle | One-hop siblings | 99.60% | 99.86% | 1.89 | 99.86% |
| Gemma | LongMemEval-S-cleaned | No expansion | 99.29% | 99.72% | 36.73 | 77.33% |
| Gemma | LongMemEval-S-cleaned | One-hop siblings | 99.53% | 99.83% | 40.70 | 85.65% |

The graph restores secondary evidence, especially for Qwen S-cleaned, but
unrestricted sibling expansion is too broad there. It retains 94% of Qwen
sessions and 86% of Gemma sessions. The capped one-hop condition has negligible
S-cleaned cost, but it also provides no additional any-gold recovery because
the base filter is already at 100%.

### Why ATANT is still below 100%

The answer-bearing notes exist. The remaining misses have four main causes.

#### 1. The conservative fallback does not activate

For Qwen, 32 of 37 misses already have one or more non-gold candidates. For
Gemma, this is 30 of 32. Empty-only 5W fallback therefore does nothing even
when the query clearly says `who`, `what`, `when`, or `where`.

Allowing 5W expansion when the base has at most one candidate raises ATANT
coverage to 99.18% for Qwen and 99.24% for Gemma, at a cost of about 3.4 rather
than 2.5 candidates per query. Always expanding reaches 99.62% and 99.67%, but
retains roughly 68% to 70% of each ATANT case.

#### 2. The question expresses a relation absent from the gold note

Questions such as `Who is my therapist?`, `Where am I based?`, and `How long
are our sessions?` name a relation. The gold note may contain only a person's
name, a concrete location, or a meeting duration. Lexical matching can select
another note containing `therapist`, `based`, or `sessions` while missing the
note that contains the answer.

#### 3. Short questions require reference and paraphrase resolution

Many misses contain references such as `his`, `her`, `he`, `we`, `our`, or
`instead`. Others use a paraphrase: `improvement` versus `noticing a
difference`, `leftovers` versus `the rest`, or `shop` versus a named repair
business. Twenty-six miss queries are shared by both ingestion models, showing
that this is largely a retrieval-method limitation rather than model-specific
tag generation.

Five Qwen and two Gemma misses have no tag or body candidate at all. They
include short confirmation questions such as `Did I mention A-?` and
paraphrased questions such as `Where did the leftovers go?`.

#### 4. Exact-gold annotations can omit equivalent evidence

Some retrieved non-gold notes can still support the answer. For `Did Tallulah
fire us?`, a retrieved note says that Tallulah wanted the contract to continue,
which supports `no`, but ATANT maps a different later note as the exact gold
source. Formal tables continue to use the annotated gold units, while final
answer evaluation should also measure whether the packed context supports the
correct answer.

### Historical decision for ranking

Keep one-hop sibling and capped parent-subtree provenance as optional ranking
signals. Do not replace the base filter with unconditional hierarchy expansion.
The graph produces real but small ATANT recovery and improves secondary-gold
coverage; its broad forms remove too little material from LoCoMo and S-cleaned.

The ranking stage should also retain low-priority candidates from the
one-candidate 5W fallback. Ranking cannot recover an annotated gold note that
the filter never admits, and that inexpensive expansion raises the ATANT
candidate ceiling above 99% for both ingestion models.

### Historical source artifacts

- `artifacts/evaluation_results/reviewer_full/qwen3-small/hierarchy_expansion/`
- `artifacts/evaluation_results/reviewer_full/gemma/hierarchy_expansion/`

## Qwen S-cleaned full-500 correction (2026-11-01)

The corrected rerun evaluates all 500 cases and 479 positive exact-note
questions from the same Experiment 2 threshold-0.15 base. Shallow graph
relations do not recover either missing unit:

| Condition | Any exact note | Every exact note | Notes kept |
| --- | ---: | ---: | ---: |
| No graph expansion | 99.79% | 99.58% | 39.99% |
| Descendants | 99.79% | 99.58% | 40.08% |
| Parent exact, two hops | 99.79% | 99.58% | 40.12% |
| Parent subtree, one hop, cap 3 | 99.79% | 99.58% | 42.10% |
| Parent subtree, two hops | 100.00% | 100.00% | 96.33% |

The graph can reach the missing evidence only through an effectively
unbounded parent subtree that admits almost every note. The practical graph
expansions therefore remain a negative result at filtering time; graph
signals may still be useful for ranking. Corrected artifacts are under
`artifacts/evaluation_results/reviewer_full/qwen3-small/hierarchy_expansion_full500/`.
