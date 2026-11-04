# Filter signal audit

## Question

Which signals admit notes that are not annotated as gold, and would removing
those signals also remove annotated gold notes?

This is a causal follow-up to the note-level compactness sweep. It first
attributes each surviving query-note pair to the channel or combination of
channels that admitted it. It then recomputes the candidate set after removing
one channel, dense tag facet, or similarity range at a time.

`Non-gold` means that the benchmark did not annotate the note as an answer
source. It does not prove that the note is semantically useless: benchmark
annotations can omit redundant or related evidence. The every-gold metric
uses only the benchmark's exact annotations.

## Run

```bash
.venv/bin/python -m \
  src.evaluations.tag_graph.retrieval.experiments.filter_signal_audit \
  --corpus-root data/four_pass_ingestion/relation_hierarchy_v1 \
  --output-dir \
  artifacts/evaluation_results/reviewer_full/qwen3-small/filter_signal_audit
```

The complete Qwen3-small run took 278.9 seconds with cached MiniLM weights and
embeddings. It writes:

- `provenance_summary.csv`: exact channel overlap for gold and non-gold pairs;
- `ablation_per_query.csv`: every query-level counterfactual;
- `ablation_summary.csv`: aggregate retention and removal effects;
- `dense_best_levels.csv`: the strongest hierarchy level for each dense match;
- `run.json`: corpus, model, revision, code hash, and runtime metadata.

Candidate generation never reads gold labels. Labels are applied after each
candidate set has been constructed.

## What currently admits the notes

The table counts query-note pairs, so a note retrieved for two questions is
counted twice. `Dense involved` includes dense-only and overlaps with another
channel. Percentages are within each gold or non-gold group.

| Benchmark | Label | Pairs | Dense involved | Lexical only | Gated 5W only | Body fringe only |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ATANT | Gold marker | 1,999 | 99.90% | 0.05% | 0.05% | — |
| ATANT | Non-gold | 4,725 | 99.85% | 0.11% | 0.04% | — |
| LoCoMo | Gold | 2,673 | 99.96% | 0.04% | 0.00% | — |
| LoCoMo | Non-gold | 959,353 | 99.50% | 0.50% | 0.00% | — |
| LongMemEval oracle | Gold | 664 | 100.00% | 0.00% | 0.00% | — |
| LongMemEval oracle | Non-gold | 3,154 | 99.75% | 0.25% | 0.00% | — |
| LongMemEval-S-cleaned | Gold | 597 | 100.00% | 0.00% | 0.00% | — |
| LongMemEval-S-cleaned | Non-gold | 53,527 | 93.07% | 6.93% | 0.00% | — |

The dense per-level tag channel is therefore the source of almost all current
gold evidence and almost all current non-gold candidates. Lexical matching is
mostly overlapping recovery. The gated 5W fallback almost never activates
because it is used only when lexical tags and one-term body overlap are both
empty.

## Removing complete channels

`Every after` is the percentage of queries retaining every annotated gold
note. `Lost queries` counts baseline every-gold successes made incomplete by
the ablation. `Non-gold removed/query` measures the average saving.

| Benchmark | Removed channel | Every after | Lost queries | Non-gold removed/query | Gold pairs removed |
| --- | --- | ---: | ---: | ---: | ---: |
| ATANT | Dense tags | 76.67% | 295 | 2.47 | 522 |
| ATANT | Lexical tags | 99.23% | 1 | 0.00 | 1 |
| ATANT | Gated 5W | 99.23% | 1 | 0.00 | 1 |
| LoCoMo | Dense tags | 95.94% | 70 | 121.61 | 74 |
| LoCoMo | Lexical tags | 99.63% | 1 | 2.55 | 1 |
| LoCoMo | Gated 5W | 99.68% | 0 | 0.00 | 0 |
| LongMemEval oracle | Dense tags | 94.94% | 18 | 2.40 | 24 |
| LongMemEval oracle | Lexical tags | 100.00% | 0 | 0.02 | 0 |
| LongMemEval oracle | Gated 5W | 100.00% | 0 | 0.00 | 0 |
| LongMemEval-S-cleaned | Dense tags | 97.49% | 8 | 106.11 | 10 |
| LongMemEval-S-cleaned | Lexical tags | 100.00% | 0 | 11.62 | 0 |
| LongMemEval-S-cleaned | Gated 5W | 100.00% | 0 | 0.00 | 0 |

Removing dense matching gives the largest reduction, but it damages every
benchmark. Removing lexical matching is safe on both LongMemEval variants in
this evaluation slice, but it loses one all-gold LoCoMo query and saves only
2.55 non-gold notes per LoCoMo query. Removing 5W loses one ATANT marker and
otherwise changes nothing. None is a safe, useful corpus-wide removal under
an all-gold-first objective.

## Raising the dense similarity threshold

| Threshold | ATANT Every | LoCoMo Every | Oracle Every | S-Cleaned Every | LoCoMo non-gold removed/query | S-Cleaned non-gold removed/query |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.15 current | 99.31% | 99.68% | 100.00% | 100.00% | 0.00 | 0.00 |
| 0.20 | 98.08% | 99.04% | 99.72% | 100.00% | 44.51 | 48.22 |
| 0.25 | 96.01% | 98.29% | 99.44% | 100.00% | 82.69 | 78.65 |
| 0.30 | 92.40% | 97.81% | 99.16% | 99.69% | 105.47 | 94.86 |
| 0.35 | 87.87% | 97.44% | 98.88% | 99.69% | 116.33 | 101.92 |

S-Cleaned alone could use 0.25 on this observed evaluation without losing an
annotated note, reducing the mean pool from 169.67 to 91.02 notes. That rule
is not benchmark agnostic: the same threshold loses 26 LoCoMo queries, two
oracle queries, and 43 ATANT queries that the baseline completed.

## Removing a hierarchy facet

The `what` facet is the main opportunity and the main risk. Removing it saves
50.19 non-gold notes per S-Cleaned query with no observed S-Cleaned gold loss,
but loses 13 LoCoMo all-gold queries and two oracle queries. On LoCoMo, every
facet removal loses at least one baseline-success query. The largest other
saving is removing `extra`, which saves 8.72 LoCoMo non-gold notes per query
and loses one all-gold query. Oracle-safe removals of `who`, `when`, `where`,
`why`, and `extra` each save at most 0.02 notes per query.

| Removed dense facet | LoCoMo: non-gold saved / lost queries | Oracle: non-gold saved / lost queries | S-Cleaned: non-gold saved / lost queries |
| --- | ---: | ---: | ---: |
| `what` | 31.36 / 13 | 0.69 / 2 | 50.19 / 0 |
| `who` | 4.76 / 1 | 0.01 / 0 | 1.24 / 0 |
| `when` | 0.96 / 4 | 0.02 / 0 | 3.69 / 0 |
| `where` | 0.55 / 2 | 0.01 / 0 | 1.31 / 0 |
| `why` | 2.61 / 1 | 0.02 / 0 | 3.16 / 0 |
| `extra` | 8.72 / 1 | 0.01 / 0 | 3.25 / 0 |

## Representative non-gold matches

These examples show why the low per-level gate produces broad pools:

- An ATANT carpool question admits an unrelated *Atomic Habits* note because
  the independent level `who: person` matches. This one broad type level is
  the strongest dense level for 370 non-gold ATANT pairs.
- LoCoMo's “Who did Maria have dinner with on May 3?” admits a note about John
  contacting organizations through the independent level `what: john`.
  `what: john` is the strongest level for 62,794 non-gold LoCoMo pairs and 106
  gold pairs. Removing it indiscriminately would remove both.
- An oracle question comparing when two appliances were purchased or failed
  admits an unrelated slow-cooker note through `what: recipe`.
- An S-Cleaned question about a completed certification admits a restaurant
  and homemade-tortilla note through `what: recommendation`.
  `what: recommendation` accounts for 2,716 non-gold S-Cleaned pairs.

The common pattern is a single generic type, entity, or topic level crossing
the 0.15 MiniLM threshold even when the complete tag path is unrelated to the
question. The earlier full-path and specificity experiments remove many such
notes, but also remove exact evidence in LoCoMo and oracle.

## Completeness recovery cost

The dense top-96 body-fringe channel is the only tested addition that raises
all three exact-evidence benchmarks to observed 100% every-gold retention.
Its contribution is concentrated in LoCoMo:

| Benchmark | Gold pairs added | Non-gold notes added/query | All-gold queries recovered |
| --- | ---: | ---: | ---: |
| ATANT marker diagnostic | 2 | 0.03 | 1 |
| LoCoMo | 6 | 58.32 | 6 |
| LongMemEval oracle | 0 | 0.07 | 0 |
| LongMemEval-S-cleaned | 0 | 8.45 | 0 |

For LoCoMo, this recovery buys six required notes at the cost of about 58.3
additional non-gold notes per query. It should remain an explicit
completeness operating point rather than silently replacing the compact
baseline.

## Decision

There is no globally removable signal in this audit that materially shrinks
the pools while preserving all observed gold evidence. The dense per-level
channel creates the excess, but it also carries required low-similarity
evidence. The current 0.15 filter and the top-96 completeness variant should
remain separate operating points.

The next useful test is a conditional rule that estimates retrieval
confidence without benchmark labels and invokes deeper recovery only for
uncertain queries. Its selection criterion must still reject any development
configuration that loses a previously retained gold note. Ranking and context
packing remain necessary because filtering alone did not separate all gold
from broad but plausible tag matches.

The follow-up [`graded_filter_scoring.md`](graded_filter_scoring.md) evaluates
depth, specificity, multi-level agreement, full-path support, and independent
lexical/body evidence as graded initial scores rather than binary gates.
