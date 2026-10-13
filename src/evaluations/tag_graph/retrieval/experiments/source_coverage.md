# Experiment 1: gold-source and answer presence

> **Result status:** Final two-model result for the pinned `main` corpus. The
> audit includes every complete case: 490 LongMemEval-S-cleaned cases for
> Qwen3-small and 423 for Gemma. Incomplete cases are excluded.

Audit date: 2026-10-13

**Paired runner:** `source_coverage.py`

## What this experiment tests

This is the pre-retrieval corpus audit. It checks whether each benchmark's
annotated evidence or expected answer content exists in the indexed notes
before filtering or ranking begins. It separates ingestion loss from invalid
benchmark annotations and strict string-matching artifacts. It performs no
retrieval and computes no ranking metrics.

ATANT supplies expected content markers rather than source-turn IDs, so it is
audited by content. Its ingested note bodies preserve each batch's source text
verbatim, surrounded by generated tags and Markdown role headings. The
benchmark's expected markers are not guaranteed to be literal excerpts from
that source text. LoCoMo and both LongMemEval variants are audited by source
identity and source-session identity.

## How to run it

The canonical command runs both ingestion models and writes them to separate
directories:

```bash
.venv/bin/python tools/run_retrieval_paper_experiments.py \
  --experiments 1 \
  --ingestion-model qwen3-small \
  --ingestion-model gemma \
  --benchmark atant --benchmark locomo \
  --benchmark longmemeval --benchmark longmemeval_s_cleaned \
  --output-root artifacts/evaluation_results/reviewer_full
```

Each model directory contains `summary.csv`, `summary.md`, `per_query.csv`,
`issues.csv`, and `run.json`.

## Result

No verified ingestion loss was found in either corpus condition.

| Benchmark | Evaluation population | Qwen3-small | Gemma | Interpretation |
| --- | ---: | ---: | ---: | --- |
| ATANT | 1,835 questions | 100.00% answer-content presence after review | 100.00% answer-content presence | Every expected answer is represented in the notes. |
| LoCoMo | 1,982 questions with evidence IDs | 100.00% of valid evidence indexed | 100.00% of valid evidence indexed | Three questions contain an invalid extra ID; four other questions have no evidence IDs. |
| LongMemEval oracle | 500 complete cases | 100.00% of gold sessions indexed | 100.00% of gold sessions indexed | Expected for oracle input; this does not test distractor rejection. |
| LongMemEval S-cleaned | Qwen 490; Gemma 423 complete cases | 100.00% of gold sessions indexed | 100.00% of gold sessions indexed | The 10 incomplete Qwen cases and 77 incomplete Gemma cases are excluded from the denominator. |

The result establishes the evidence ceiling for later experiments: when a
later filter or ranker misses a valid annotated source, the source was
available in the indexed corpus.

## ATANT content audit

ATANT's strict diagnostic requires all benchmark `expected_contains` strings
to appear literally in one note. Qwen3-small passes that diagnostic for 1,816
of 1,835 questions (98.96%); Gemma passes it for 1,817 (99.02%). This does not
measure whether ingestion copied the source faithfully: some ATANT labels are
semantic shorthand that does not occur literally in the original batch. The
note can therefore be a verbatim copy of the source and still fail this label
comparison.

For Qwen3-small, all 17 ordinary strict misses contain the normalized gold
answer. The remaining two are semantic equivalents confirmed from the saved
notes:

- `19_q5`: the original source says `Three weeks` and `noticing a difference`,
  while the benchmark marker asks for `3 weeks` and `improvement`. The note
  preserves the original wording.
- `225_q5`: the original source says `hormone replacement therapy`, while the
  benchmark marker uses the acronym `HRT`. The note again preserves the
  original wording.

For Gemma, all 18 strict misses contain the normalized gold answer. After the
normalization and semantic checks, both models contain answer evidence for all
1,835 ATANT questions. These exceptions reflect benchmark-label wording, not
loss or paraphrasing by ingestion.

## LoCoMo annotation issues

LoCoMo contains 1,986 questions. Four inference questions have no evidence IDs
and are therefore not evaluable by source identity:

- `conv-26_q31`
- `conv-26_q47`
- `conv-50_q40`
- `conv-50_q43`

The remaining 1,982 questions have at least one valid annotated source, and
every valid source is indexed for both models. Three of those questions also
contain one invalid source ID in the benchmark:

- `conv-42_q59`: `D10:19` does not exist; dialogue 10 ends at `D10:16`.
- `conv-42_q89`: `D` is not a valid dialogue-turn ID.
- `conv-47_q39`: `D4:36` does not exist; dialogue 4 ends at `D4:25`.

The other annotated sources for these questions are valid and indexed. These
are benchmark annotation defects rather than ingestion omissions.

## LongMemEval scope

All 500 oracle cases have valid gold-session IDs and an indexed note for every
gold session under both models. S-cleaned has the same 100% result among the
completed cases: 490 Qwen3-small and 423 Gemma. Percentages are calculated
from those completed populations rather than 500.

Some LongMemEval session fragments are assistant-first or otherwise
non-alternating. The v6 normalization assumed user-first alternating turns, so
role attribution and note coverage for those fragments are imperfect. We
report the frozen v6 result as preliminary and will provide a role-aware
rerun. This limitation concerns role fidelity inside indexed notes; the source
identity audit above still finds every annotated gold session in the frozen
corpus.

## Scope and limits

This experiment establishes source and answer-content availability. It does
not establish semantic fidelity for every generated note, complete coverage
of unannotated source turns, correct role attribution in every source
fragment, filtering quality, ranking quality, or downstream answer accuracy.

The detailed evidence is stored under:

- `artifacts/evaluation_results/reviewer_full/qwen3-small/source_coverage/`
- `artifacts/evaluation_results/reviewer_full/gemma/source_coverage/`

`per_query.csv` records every audited question, `issues.csv` records every
annotation or string-matching exception, and `run.json` pins the dataset
hashes, corpus paths, implementation hash, Git revision, and evaluation time.
