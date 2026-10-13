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

No answer-content loss was found for ATANT, no valid annotated source-turn loss
was found for LoCoMo, and every LongMemEval gold session ID is represented.
The current LongMemEval corpora use the corrected role-aware message identity.

| Benchmark | Evaluation population | Qwen3-small | Gemma | Interpretation |
| --- | ---: | ---: | ---: | --- |
| ATANT | 1,835 questions | 100.00% answer-content presence after review | 100.00% answer-content presence | Every expected answer is represented in the notes. |
| LoCoMo | 1,982 questions with evidence IDs | 100.00% of valid evidence indexed | 100.00% of valid evidence indexed | Three questions contain an invalid extra ID; four other questions have no evidence IDs. |
| LongMemEval oracle | 500 complete cases | 100.00% of gold sessions indexed | 100.00% of gold sessions indexed | The current corpus uses role-aware message identities. |
| LongMemEval S-cleaned | Qwen 490; Gemma 423 complete cases | 100.00% of gold sessions indexed | 100.00% of gold sessions indexed | Incomplete cases are excluded from each model's denominator. |

The result establishes the source-identity ceiling for later experiments:
when a later filter or ranker misses a valid annotated source, that source was
available in the indexed corpus. ATANT additionally establishes answer-content
presence because its labels do not provide source IDs.

## ATANT content audit

ATANT's strict diagnostic requires all benchmark `expected_contains` strings
to appear literally in one note body. Generated tag headers are excluded from
this check. Both Qwen3-small and Gemma pass that diagnostic for 1,816 of 1,835
questions (98.96%). This does not measure whether ingestion copied the source
faithfully: all 19 failed marker sets contain at least one ATANT label that
does not occur literally in the original source batch. The labels are
semantic answer aliases rather than guaranteed quotations. They can be
semantically correct for answer grading while being unsuitable as a
verbatim-source check.

Conservative token normalization resolves 16 of the 19 cases for both models.
The remaining three are semantic equivalents confirmed directly against the
original source and saved notes:

- `19_q5`: the original source says `Three weeks` and `noticing a difference`,
  while the benchmark marker asks for `3 weeks` and `improvement`. The note
  preserves the original wording.
- `204_q7`: the original source says `wasn't a culture fit`, while the marker
  asks for `not a culture fit`.
- `225_q5`: the original source says `hormone replacement therapy`, while the
  benchmark marker uses the acronym `HRT`. The note again preserves the
  original wording.

After normalization and semantic review, both models contain answer evidence
for all 1,835 ATANT questions. The two models have identical source-body
coverage. The earlier apparent one-question advantage for Gemma came from
searching generated tag headers: Gemma emitted an `hrt` tag while Qwen3-small
used the expanded phrase. The corrected audit searches only verbatim note
bodies, so generated tags cannot create a false source-content match.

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

## LongMemEval scope and role-aware identity

All 500 oracle cases have valid gold-session IDs, and every gold session has at
least one indexed note under both models. S-cleaned has the same session-level
identity result among the completed cases: 490 Qwen3-small and 423 Gemma.
Percentages are calculated from those completed populations rather than 500.

The current adapter uses `role_aware_messages_v2`. It reads each recorded role,
removes genuinely empty placeholders, pairs only an adjacent user followed by
an assistant, and retains unmatched nonempty user or assistant messages as
one-speaker interactions. Message-based IDs prevent notes made by the old
positional adapter from being silently reused.

All 2,000 local LongMemEval case manifests across oracle and S-cleaned for
Qwen3-small and Gemma record `note_identity_version` as
`role_aware_messages_v2`. The older `reserved_slots_v1` corpus had the
positional-pairing problem; that warning does not apply to the pinned `main`
corpus evaluated here.

## Scope and limits

This experiment establishes ATANT answer-content availability, LoCoMo valid
source-turn availability, and LongMemEval gold-session identity. It does not
establish semantic fidelity for every generated note, complete coverage of
unannotated source turns, filtering quality, ranking quality, or downstream
answer accuracy.

The detailed evidence is stored under:

- `artifacts/evaluation_results/reviewer_full/qwen3-small/source_coverage/`
- `artifacts/evaluation_results/reviewer_full/gemma/source_coverage/`

`per_query.csv` records every audited question, `issues.csv` records every
annotation or string-matching exception, and `run.json` pins the dataset
hashes, corpus paths, implementation hash, Git revision, and evaluation time.
