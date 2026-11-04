# Experiment 5A–5C: completed session-ranking baseline

Report date: 2026-10-10

**Paired runner:** `ranking_features.py`

**Status:** Complete on the frozen `relation_hierarchy_v1` Qwen3-small
corpora for ATANT, LoCoMo, and LongMemEval oracle. LongMemEval-S-cleaned is
deferred until its corpus is complete.

## Research question

After filtering has produced a set of candidate notes or sessions, which
understandable signals put the gold evidence near the top, and how should those
signals be combined?

The candidate set is frozen to the Experiment 3 filter throughout this
experiment: all positive WordNet-expanded tag matches, one-word note-body
matches, and 5W expansion only when that union is empty. Because filtering is
fixed, changes in the numbers below come only from changing candidate order.

For LoCoMo, the runner groups notes by source session and ranks each session
once. Its reported MRR is a session-selection diagnostic. Experiment 5D will
retest useful signals when individual notes are the retrieval unit and context
is limited by tokens.

## How the experiment works

Experiment 5 has three parts:

1. **Basic signals:** Test ordinary word, tag, source-channel, and time signals
   alone and in small combinations.
2. **Structured signals:** Add exact names, explicit dates, nearby query
   concepts, state cues such as *planned* or *canceled*, and a current-state
   update heuristic. Also test a penalty for returning very similar items.
3. **Weight search:** Group the signals into lexical, tag, source provenance,
   and structured evidence. Try group weights in 25-percentage-point steps,
   with either 0% or 10% query-sensitive recency.

The weight search contains 60 configurations. The complete run contains 100
conditions after individual signals, earlier combinations, removal tests, and
diversity tests are included.

## Protocol

| Item | Choice |
| --- | --- |
| Corpus | `relation_hierarchy_v1`, Qwen3-small |
| Benchmarks | ATANT core and stress splits; LoCoMo; LongMemEval oracle |
| Candidate unit | Note for ATANT; source session for LoCoMo and LongMemEval oracle |
| Candidate filter | Frozen Experiment 3 two-tier union with empty-only 5W fallback |
| Split | Stable 30% development and 70% held-out evaluation split, grouped by benchmark case |
| Selection rule | Highest macro development MRR@5, then Recall@5, then Hit@1 |
| Primary metric | MRR@5: the reciprocal rank of the first gold item, if it is in the top five |
| Other metrics | Hit@1, Hit@3, Hit@5, mean gold Recall@5, and every-gold@5 |
| Gold-label access | Gold is consulted only after candidate generation and scoring |

All queries from one memory history stay on the same side of the split. Each
signal is max-normalized over the complete indexed case before the surviving
candidates are ranked.

## Signals tested

### Words and tags

- **Body IDF and BM25:** Reward query words in the note body, giving more value
  to rare words and accounting for document length.
- **Rare exact terms and phrase match:** Reward distinctive exact words and
  adjacent query-word pairs.
- **Focus:** Prefer a note centered on the matched subject over a long note
  that mentions it incidentally.
- **Tag IDF and tag specificity:** Reward rare tag matches and deeper matching
  tag paths.
- **5W compatibility:** Reward agreement with `who`, `what`, `when`, `where`,
  or `why` tag facets.

### Structured evidence

- **Entity match:** Match capitalized or all-caps query terms, which usually
  represent names or named things, against note text and tags.
- **Date match:** Match explicit months, weekdays, day numbers, and years
  against note text, tags, and the note timestamp.
- **Concept proximity:** Reward notes where several matched query concepts
  occur close together.
- **Status match:** Match explicit planned, completed, canceled, denied, or
  hypothetical wording in the question and note.
- **Supersession:** For current-state questions, prefer newer notes and give an
  extra boost to update wording such as *changed*, *moved*, or *switched*.

These are deterministic surface-text heuristics. They do not use a named
entity model or a semantic model. Hierarchy-distance signals are outside this
fixed-candidate experiment because its filter does not include the optional
Experiment 4 hierarchy expansion; that interaction belongs in Experiment 7.

### Time, provenance, and diversity

- **Source priority and channel agreement:** Reward candidates reached by a
  direct tag match, body match, or several filter channels.
- **Unconditional recency:** Always prefer newer evidence; retained as a
  diagnostic only.
- **Query-sensitive recency:** Use time ordering only for questions containing
  cues such as *latest*, *currently*, *first*, or *previous*.
- **Diversity penalty:** During top-five selection, penalize a candidate whose
  words and tags substantially duplicate an item already selected.

## How to run it

From the repository root:

```bash
.venv/bin/python -m \
  src.evaluations.tag_graph.retrieval.experiments.ranking_features \
  --benchmark atant --benchmark locomo --benchmark longmemeval \
  --corpus-version relation_hierarchy_v1 \
  --output-dir \
  artifacts/evaluation_results/relation_hierarchy_v1/experiments/ranking_features
```

Add `--smoke` for one case and at most five queries per benchmark condition.
Use repeated `--condition` arguments to select named conditions.

The output directory contains `summary.csv`, `summary.md`,
`development_macro.csv`, `conditions.csv`, `per_query.csv`, `queries.csv`,
`candidate_scores.csv`, and `run.json`. Together they record every condition,
ranking, score component, corpus identity, and implementation hash needed to
reproduce or audit the tables below.

## Selected score

The development split selected this group-level mixture:

| Evidence group | Weight | What it represents |
| --- | ---: | --- |
| Lexical evidence | 25% | Body IDF, BM25, rare exact terms, phrases, and focus |
| Tag evidence | 25% | Tag IDF, tag specificity, and 5W compatibility |
| Structured evidence | 50% | Entity, date, concept proximity, status, and supersession |
| Source provenance | 0% | Which filter channel found the candidate |
| Query-sensitive recency | 0% | Direct time-order preference |

Within those groups, the largest individual weights are tag IDF (16.25%),
entity match (12.5%), date match (12.5%), concept proximity (12.5%), and body
IDF (10%). The full exact weights are recorded in `conditions.csv`.

The two best development configurations are extremely close:

| Development configuration | Macro MRR@5 |
| --- | ---: |
| **25% lexical, 25% tag, 0% provenance, 50% structured** | **0.91163** |
| 25% lexical, 25% tag, 25% provenance, 25% structured | 0.91154 |

The difference is 0.00010 MRR. The selected point should therefore be treated
as a good region of the tested grid, rather than a uniquely optimal set of
weights. The grid is coarse and does not prove that 25-point steps are optimal.

## Held-out results

### Performance of the selected score

| Benchmark | Gold survives filtering | MRR@5 | Gold first | Gold in top 5 | Gold Recall@5 | Every gold in top 5 | Mean candidates |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ATANT | 97.93% | **0.9025** | 84.23% | 97.86% | 89.21% | 82.85% | 2.44 |
| LoCoMo | 100.00% | **0.7928** | 71.44% | 91.04% | 86.23% | 82.53% | 25.52 |
| LongMemEval oracle | 100.00% | 1.0000 | 100.00% | 100.00% | 99.31% | 98.25% | 1.83 |

“Gold survives filtering” means at least one gold item is somewhere in the
candidate set before ranking. “Gold first” means the first result is gold.
“Every gold in top 5” is stricter and matters when an answer needs evidence
from multiple sessions.

LongMemEval oracle is not useful for distinguishing these rankers. Its filter
returns fewer than two sessions on average, and every tested condition places
a gold session first. LoCoMo is the informative ranking benchmark because it
retains about 26 candidates per question.

### Improvement over the earlier Experiment 5A score

| Benchmark | Earlier MRR@5 | Selected MRR@5 | Change | Earlier gold first | Selected gold first |
| --- | ---: | ---: | ---: | ---: | ---: |
| ATANT | 0.9016 | 0.9025 | +0.0010 | 84.00% | 84.23% |
| LoCoMo | 0.7473 | 0.7928 | **+0.0455** | 64.73% | **71.44%** |
| LongMemEval oracle | 1.0000 | 1.0000 | 0.0000 | 100.00% | 100.00% |
| **Macro average** | **0.8830** | **0.8984** | **+0.0155** | — | — |

On held-out LoCoMo questions, the selected score improves first-gold rank for
148 questions and worsens it for 68; 677 are unchanged. It moves a gold
session into rank one for 91 questions and moves one out of rank one for 31.
ATANT changes only 56 first-gold ranks: 29 improve and 27 worsen. This confirms
that the aggregate gain is primarily a LoCoMo ranking improvement.

### Which structured signals matter?

Each row below removes one signal from the selected score while leaving the
other selected weights unchanged.

| Condition | ATANT MRR@5 | LoCoMo MRR@5 | LongMemEval MRR@5 | Macro MRR@5 | Change from full score |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Full selected score** | 0.9025 | **0.7928** | 1.0000 | **0.8984** | — |
| Remove entity match | 0.9004 | 0.7920 | 1.0000 | 0.8975 | -0.0010 |
| Remove date match | 0.9025 | 0.7762 | 1.0000 | 0.8929 | **-0.0055** |
| Remove concept proximity | **0.9049** | 0.7690 | 1.0000 | 0.8913 | **-0.0071** |
| Remove status match | 0.9015 | 0.7934 | 1.0000 | 0.8983 | -0.0002 |
| Remove supersession | 0.9034 | 0.7920 | 1.0000 | 0.8985 | +0.0000 |

Concept proximity and explicit date matching provide the clearest evidence of
useful additional ranking information. Their contribution is concentrated in
LoCoMo. Entity matching gives a small positive macro effect. Status matching
is nearly neutral, and the current supersession heuristic has no measurable
aggregate benefit. Those last two should remain provisional until the
robustness and failure-analysis experiments show specific query groups where
they help.

### Recency and diversity

Unconditional recency is harmful: its held-out macro MRR@5 is 0.6083, below
the deterministic-random control at 0.6313. Query-sensitive recency is safer,
but the development split selected zero direct recency weight. Adding 10%
query-sensitive recency to the winning mixture reaches 0.8990 on the held-out
split, versus 0.8984 without it, while scoring lower on development. The
held-out split is not used to reverse the frozen selection.

A 10% diversity penalty lowers macro MRR@5 by 0.0003. A 25% penalty changes it
by less than 0.00001 and slightly reduces LoCoMo every-gold@5. This experiment
does not show a useful diversity gain.

## Interpretation

The basic lexical and tag signals remain necessary, but neither is sufficient
for LoCoMo. The selected score gains by asking more specific questions about
the match: does the explicit date agree, and do the query's concepts appear
together in one coherent passage? These signals help distinguish a relevant
session from many sessions that merely contain one overlapping word or tag.

Filtering still sets an upper bound. ATANT loses gold evidence for 2.07% of
held-out queries before ranking, so no ranker using this candidate set can
recover those cases. LoCoMo retains at least one gold session for every query;
its remaining gap is mainly an ordering problem and, for a very small number
of queries, a missing additional gold session.

## Decision for the next stage

Carry the selected structured score into the deferred Experiment 6 follow-up
as the main interpretable baseline. Keep the earlier 5A score, text-only score,
and BM25 as ablations. The WIP experiment will compare them with localized
TagGraph, adaptive graph, graph diffusion, embeddings, and rerankers on the
same fixed candidate sets. Experiment 7 will test whether the ranking result
changes under smaller filters and optional hierarchy expansion.
