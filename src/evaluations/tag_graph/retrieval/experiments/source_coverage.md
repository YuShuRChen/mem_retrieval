# Experiment 1: gold-source and answer presence

> **Result status:** Final Qwen3-small result for the pinned `main` corpus and
> the latest completed Gemma audit artifact. The corrected Qwen3-small audit
> includes all 500 LongMemEval-S-cleaned cases. The Gemma table below remains
> the 423-complete-case audit and is not silently updated from a newer corpus
> count until that experiment is rerun. Incomplete cases are excluded.

> **Newer provisional audit (2026-11-09):** Experiment 1 now passes on the 487
> currently complete Gemma S-cleaned cases: 466 positive-evidence and 21
> abstention cases, with 100% exact-note indexing and source-text preservation.
> See [`gemma_487_provisional_20261109.md`](gemma_487_provisional_20261109.md).
> The historical table below remains intact for provenance.

Audit date: 2026-10-13; Qwen completion-policy correction: 2026-11-01

**Paired runner:** `source_coverage.py`

## What this experiment tests

This is the pre-retrieval corpus audit. It checks whether each benchmark's
annotated evidence or expected answer content exists in the indexed notes
before filtering or ranking begins. It reports coarse source-session coverage
separately from exact answer-bearing-note coverage. It separates ingestion
loss from invalid benchmark annotations and strict string-matching artifacts.
It performs no retrieval and computes no ranking metrics.

ATANT supplies expected content markers rather than source-turn IDs, so it is
audited by content. LoCoMo labels exact dialogue turns, which map one-to-one to
notes. LongMemEval supplies both coarse answer-session IDs and message-level
`has_answer` labels; the role-aware adapter maps each marked source message to
its particular note. Its 21 abstention cases have no positive `has_answer`
message and are excluded from positive-note percentages.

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
Every exact LoCoMo evidence turn and every positive LongMemEval `has_answer`
interaction also maps to an indexed note containing the labeled source text.
The current LongMemEval corpora use the corrected role-aware message identity.

| Benchmark | Evaluation population | Qwen3-small | Gemma | Interpretation |
| --- | ---: | ---: | ---: | --- |
| ATANT | 1,835 questions | 100.00% answer-content presence after review | 100.00% answer-content presence after review | ATANT has no official source-note label. |
| LoCoMo | 1,982 questions with evidence IDs | 100.00% exact evidence notes indexed; 100.00% labeled source text preserved | 100.00%; 100.00% | The labels identify dialogue turns directly. |
| LongMemEval oracle | 479 positive-evidence cases; 21 abstention cases | 100.00% exact evidence notes indexed; 100.00% labeled source text preserved | 100.00%; 100.00% | All 500 gold-session sets are also represented. |
| LongMemEval S-cleaned | Qwen: 479 positive + 21 abstention; Gemma: 405 positive + 18 abstention | 100.00% exact evidence notes indexed; 100.00% labeled source text preserved | 100.00%; 100.00% | Percentages exclude incomplete and abstention cases. |

The result establishes the exact-note availability ceiling for later
experiments. A later LongMemEval note receives relevance credit only when its
interaction contains a message marked `has_answer`; other notes from the same
gold session are not relevant notes. Session coverage remains a separately
labeled diagnostic. ATANT establishes answer-content presence because its
labels do not provide source IDs.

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
every valid source maps to its particular indexed note for both models. The
complete labeled turn text is preserved literally in every mapped note. Three
of those questions also
contain one invalid source ID in the benchmark:

- `conv-42_q59`: `D10:19` does not exist; dialogue 10 ends at `D10:16`.
- `conv-42_q89`: `D` is not a valid dialogue-turn ID.
- `conv-47_q39`: `D4:36` does not exist; dialogue 4 ends at `D4:25`.

The other annotated sources for these questions are valid and indexed. These
are benchmark annotation defects rather than ingestion omissions.

## LongMemEval scope and role-aware identity

All 500 oracle cases have valid gold-session IDs, and every gold session has at
least one indexed note under both models. Of these, 479 contain positive
message-level `has_answer` annotations. Every marked interaction maps to its
particular note, and every marked source message is preserved literally.

S-cleaned has the same result among completed cases. Qwen3-small has 479
positive-evidence cases and 21 abstention cases among all 500 cases; Gemma has
405 positive-evidence cases and 18 abstention cases among 423 completed cases.
Every marked interaction and marked source message is present. Percentages are
calculated only over the completed positive-evidence populations.

The Qwen corpus contains one audited `synthetic_no_response` interaction in
case `505af2f5`. Its source-exclusion record is valid and ingestion correctly
returns `success_empty`, so that case has 252 notes for 253 normalized
interactions. The old completeness check incorrectly required one note for
every interaction and excluded the case. Completion now counts only
interactions that are expected to produce notes; no synthetic note was added.

The current adapter uses `role_aware_messages_v2`. It reads each recorded role,
removes genuinely empty placeholders, pairs only an adjacent user followed by
an assistant, and retains unmatched nonempty user or assistant messages as
one-speaker interactions. Message-based IDs prevent notes made by the old
positional adapter from being silently reused. Queries retain answer-session
IDs as provenance and expose exact `has_answer` interaction IDs as note-level
relevance. The shared evaluator therefore does not label every note from an
answer session as relevant and does not deduplicate notes by session.

All 2,000 local LongMemEval case manifests across oracle and S-cleaned for
Qwen3-small and Gemma record `note_identity_version` as
`role_aware_messages_v2`. The older `reserved_slots_v1` corpus had the
positional-pairing problem; that warning does not apply to the pinned `main`
corpus evaluated here.

## Scope and limits

This experiment establishes ATANT answer-content availability, exact LoCoMo
source-turn availability and preservation, and exact positive LongMemEval
message-note availability and preservation. It does not establish semantic
fidelity for unannotated source turns, filtering quality, ranking quality, or
downstream answer accuracy.

The detailed evidence is stored under:

- `artifacts/evaluation_results/reviewer_full/qwen3-small/source_coverage_full500/`
- `artifacts/evaluation_results/reviewer_full/gemma/source_coverage/`

`per_query.csv` records every audited question, `issues.csv` records every
annotation or string-matching exception, and `run.json` pins the dataset
hashes, corpus paths, implementation hash, Git revision, and evaluation time.
