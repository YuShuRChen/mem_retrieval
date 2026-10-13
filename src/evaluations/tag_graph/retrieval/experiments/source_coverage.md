# Experiment 1: gold-source and answer presence

> **Result status:** The checked-in numbers are historical Qwen3-small preliminary results. The paper result requires the independent Qwen3-small and Gemma rerun, includes only complete cases, and saves each model under its own output directory. See `../EXPERIMENTS.md` for the canonical command and metric definitions.


Audit date: 2026-10-08

**Paired runner:** `source_coverage.py`

## What this experiment tests

This is the pre-retrieval corpus audit. It checks whether each benchmark's
annotated answer evidence exists in the source data and in the indexed notes
before filtering or ranking begins. It separates ingestion loss from invalid
benchmark annotations and strict-string matching artifacts.

## How to run it

From the repository root:

```bash
.venv/bin/python -m \
  src.evaluations.tag_graph.retrieval.experiments.source_coverage \
  --benchmark atant --benchmark locomo --benchmark longmemeval \
  --benchmark longmemeval_s_cleaned \
  --ingestion-model qwen3-small \
  --corpus-version main \
  --output-dir \
  artifacts/evaluation_results/reviewer_full/qwen3-small/source_coverage
```

The command writes `summary.csv`, `summary.md`, `per_query.csv`, `issues.csv`,
and `run.json` to the output directory.

## Decision

The completed Qwen3-small portion of the paper relation-hierarchy ingestion
passed this gold-coverage audit for ATANT, LoCoMo, and LongMemEval oracle. No
valid annotated gold source that exists in those benchmark data is missing
from the indexed notes.

| Benchmark | Benchmark queries | Identity-evaluable queries | Available gold evidence indexed | Annotation or marker notes |
| --- | ---: | ---: | ---: | --- |
| ATANT | 1,835 | 1,835 | 100.00% after semantic review | 19 strict string mismatches; all answer content is present |
| LoCoMo | 1,986 | 1,979 | 100.00% of recoverable valid evidence | 4 questions lack evidence IDs; 3 contain an invalid ID |
| LongMemEval oracle | 500 | 500 | 100.00% | No source-coverage issue found |

The three apparent LoCoMo misses are defects in LoCoMo's source annotations,
not turns dropped by our ingestion. Each annotation names a dialogue-turn ID
that is absent or malformed in the original benchmark file. Other valid
evidence for those questions is indexed, and every recoverable gold session is
represented in the corpus.

This audit evaluates corpus coverage only. It does not filter or rank notes.

## Corpus identity

`relation_hierarchy_v1` is the output directory name configured for the paper
ingestion. It is not a separate pipeline generation. The artifacts were
produced by pipeline `four_pass_hierarchical_v6` and are published through the
Hugging Face branch `four-pass-v6-paper-relation-hierarchy-v1`.

The larger paper ingestion was still running when this audit was performed.
This report covers only the three Qwen3-small benchmark outputs that had
already completed and were downloaded locally:

- ATANT;
- LoCoMo; and
- LongMemEval oracle.

It does not cover LongMemEval S-cleaned or any model output that was still in
progress. Continued updates to the same Hugging Face branch do not change the
three local corpora used by this recorded audit unless those corpora are
republished and downloaded again.

## LongMemEval oracle

- All 500 queries have valid annotated gold-session IDs.
- Every annotated gold session has at least one indexed note.
- No source-coverage issue was found.

This is expected for the oracle variant and does not measure rejection of
distractor sessions.

## LoCoMo

- The dataset contains 1,986 questions.
- Four inference questions contain no evidence IDs and therefore cannot be
  evaluated by source identity:
  - `conv-26_q31`
  - `conv-26_q47`
  - `conv-50_q40`
  - `conv-50_q43`
- Among the remaining 1,982 questions, every valid evidence ID has an indexed
  note and every recoverable annotated session is indexed.
- Three questions contain one invalid evidence ID each:
  - `conv-42_q59`: `D10:19` does not exist; dialogue 10 ends at `D10:16`.
  - `conv-42_q89`: `D` is not a valid dialogue-turn ID.
  - `conv-47_q39`: `D4:36` does not exist; dialogue 4 ends at `D4:25`.
- The other evidence IDs for those questions are valid and indexed. These are
  benchmark annotation defects rather than ingestion omissions.

## ATANT

- The benchmark contains 1,835 questions across the core and stress splits.
- The strict benchmark rule, which requires literal expected substrings inside
  one note, matches 1,816 questions.
- Conservative token comparison matches 17 of the 19 strict misses. These
  misses come from line breaks, punctuation, inserted function words, number
  formatting, word order, or singular/plural differences. The answer content
  is present in the notes.
- Two cases require semantic review, and both are also present:
  - `19_q5`: the marker asks for `3 weeks` and `improvement`; the note says
    `Three weeks`, `noticing a difference`, and `progress is encouraging`.
  - `225_q5`: the marker uses the acronym `HRT`; the note contains the full
    phrase `hormone replacement therapy`.

After these two manual reviews, all 1,835 ATANT answers are represented in the
ingested notes.

## Conclusion

No verified gold-source or answer-content loss was found in the three completed
Qwen3-small benchmark outputs audited here. Future filtering experiments should
retain the four LoCoMo questions without evidence IDs as non-evaluable for
identity-based gold survival, and should distinguish the three invalid LoCoMo
annotations from retrieval failures.

## Scope and limits

This result establishes that:

- every valid LoCoMo evidence turn and recoverable gold session is represented;
- every LongMemEval oracle gold session is represented; and
- the expected ATANT answer content is represented, including the two cases
  confirmed by semantic review.

It does not establish complete coverage of every unannotated source turn,
semantic fidelity of every generated note, correct role attribution in every
source fragment, or retrieval and ranking quality. LongMemEval oracle coverage
is expected by construction and does not test removal of distractor sessions.

## Supporting output files

The detailed evidence is stored in the configured output directory:

- `summary.csv` and `summary.md`: aggregate coverage results;
- `per_query.csv`: one audit row per benchmark question;
- `issues.csv`: invalid annotations and content-match review cases; and
- `run.json`: dataset paths and hashes, corpus paths, implementation hash, Git
  revision, and evaluation timestamp.
