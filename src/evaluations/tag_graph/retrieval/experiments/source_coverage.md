# Experiment 1: gold-source and answer presence

> **Result status:** Final two-model result for the metrics this experiment
> measures. The audit includes every complete case: 490 LongMemEval-S-cleaned
> cases for Qwen3-small and 423 for Gemma. LongMemEval session-identity coverage
> remains preliminary because the frozen v6 adapter has a known role-pairing
> limitation described below.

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

No answer-content loss was found for ATANT, and no valid annotated source-turn
loss was found for LoCoMo. Every LongMemEval gold session ID is represented,
but this experiment cannot establish that every answer-bearing turn inside
those sessions was ingested with the correct role.

| Benchmark | Evaluation population | Qwen3-small | Gemma | Interpretation |
| --- | ---: | ---: | ---: | --- |
| ATANT | 1,835 questions | 100.00% answer-content presence after review | 100.00% answer-content presence | Every expected answer is represented in the notes. |
| LoCoMo | 1,982 questions with evidence IDs | 100.00% of valid evidence indexed | 100.00% of valid evidence indexed | Three questions contain an invalid extra ID; four other questions have no evidence IDs. |
| LongMemEval oracle | 500 complete cases | 100.00% of gold session IDs represented | 100.00% of gold session IDs represented | Session-level identity only; it does not prove complete or correct turn-level ingestion. |
| LongMemEval S-cleaned | Qwen 490; Gemma 423 complete cases | 100.00% of gold session IDs represented | 100.00% of gold session IDs represented | Incomplete cases are excluded; the frozen v6 role-pairing limitation still applies. |

For ATANT and LoCoMo, the result establishes the evidence ceiling for later
experiments: when a later filter or ranker misses valid annotated evidence,
that evidence was available in the indexed corpus. For LongMemEval, it
establishes only a session-identity ceiling. It does not establish a complete
answer-evidence ceiling within each session.

## ATANT content audit

ATANT's strict diagnostic requires all benchmark `expected_contains` strings
to appear literally in one note. Qwen3-small passes that diagnostic for 1,816
of 1,835 questions (98.96%); Gemma passes it for 1,817 (99.02%). This does not
measure whether ingestion copied the source faithfully: some ATANT labels are
semantic answer aliases rather than quotations and do not occur literally in
the original batch. This is not necessarily a benchmark error: the label is
semantically correct, but it is unsuitable as a verbatim-source check. The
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

All 500 oracle cases have valid gold-session IDs, and every gold session has at
least one indexed note under both models. S-cleaned has the same session-level
identity result among the completed cases: 490 Qwen3-small and 423 Gemma.
Percentages are calculated from those completed populations rather than 500.

Some LongMemEval session fragments are assistant-first or otherwise
non-alternating. The v6 normalization assumed user-first alternating turns, so
role attribution and note coverage for those fragments are imperfect. A gold
session can therefore count as present because it has at least one indexed
note even when a different answer-bearing turn was skipped or assigned the
wrong role. We report the frozen v6 LongMemEval result as preliminary and will
provide a role-aware rerun.

## Scope and limits

This experiment establishes ATANT answer-content availability, LoCoMo valid
source-turn availability, and LongMemEval gold-session identity. It does not
establish LongMemEval answer-turn completeness, semantic fidelity for every
generated note, complete coverage of unannotated source turns, correct role
attribution in every source fragment, filtering quality, ranking quality, or
downstream answer accuracy.

The detailed evidence is stored under:

- `artifacts/evaluation_results/reviewer_full/qwen3-small/source_coverage/`
- `artifacts/evaluation_results/reviewer_full/gemma/source_coverage/`

`per_query.csv` records every audited question, `issues.csv` records every
annotation or string-matching exception, and `run.json` pins the dataset
hashes, corpus paths, implementation hash, Git revision, and evaluation time.
