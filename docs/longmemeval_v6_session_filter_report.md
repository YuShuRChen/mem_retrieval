# Preliminary LongMemEval v6 session-filter evaluation

## Scope and interpretation

This is a retrieval **filtering** evaluation of the frozen Qwen3-small
LongMemEval-S-cleaned TagGraph corpus. A filter returns an unordered set of
candidate sessions. This report measures whether the set includes the annotated
gold sessions and how many sessions it retains. It does not measure session
ranking, note ranking, or answer quality.

> Some LongMemEval session fragments are assistant-first or otherwise non-alternating. The v6 normalization assumed user-first alternating turns, so role attribution and note coverage for those fragments are imperfect. We report the frozen v6 result as preliminary and will provide a role-aware rerun.

The source is `benchmark/longmemeval/longmemeval_s_cleaned.json` (500 cases).
The evaluated notes are under
`data/four_pass_ingestion/longmemeval/longmemeval_s_cleaned/tag_graph/openai/qwen3-small`
at local data commit `3b1da98672154c522427ac27c718672622d9db36`.
The Qwen3-small directory tree was verified identical to the later Hugging Face
`four-pass-v6` branch snapshot `a17410526bbb1dae86ca2573746dbc14c6a70892`.
The exact source hash and run configuration are in the
[run summary](../artifacts/evaluation_results/session_filtering/qwen3-small_v6_s_cleaned/summary.json).

Ten cases with substantive user messages skipped by the v6 positional adapter
were excluded: `15745da0`, `1c549ce4`, `853b0a1d`, `affe2881`, `dc439ea3`,
`e56a43b9`, `f0853d11`, `gpt4_0a05b494`, `gpt4_5dcc0aab`, and
`gpt4_8e165409`. The other 490 cases have at least one indexed note in every
annotated gold session; no gold-session source-coverage failures were found.
This exclusion removes visible omissions, but it does not repair role attribution
in the retained corpus.

## Method

The evaluator reconstructs the historical v6 note-prefix-to-session mapping
from the source records without invoking the in-progress role-aware adapter.
For each case, it unions note-body tokens and note-tag tokens by session. The
filter tests an overlap requirement of 1–5 distinct query tokens against body
tokens, tag tokens, or their union. It uses no gold labels and returns no order.
The all-indexed-sessions filter supplies a coverage ceiling; sessions without
notes cannot enter this candidate set. The sweep is deliberately
simple; it tests whether this low-cost filter family can reduce the candidate
set while retaining gold evidence.

Cases were assigned deterministically by case ID to 399 development and 91
held-out test queries. The configuration with the fewest mean candidates among
those retaining **all gold sessions** for at least 99% of development queries
was selected. Gold IDs were used only after filtering for measurement and
configuration selection on the development split. The 91 test cases were not
used for that selection.

## Results

| Filter | Development all-gold | Test all-gold | Test any-gold | Mean test candidates | Mean test reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| All indexed sessions | 399/399 (100%) | 91/91 (100%) | 91/91 (100%) | 48.46 | 0% |
| Body token overlap ≥1 | 393/399 (98.50%) | 86/91 (94.51%) | 91/91 (100%) | 32.75 | 32.26% |
| Tag token overlap ≥1 | 371/399 (92.98%) | 82/91 (90.11%) | 89/91 (97.80%) | 15.89 | 67.13% |
| Body **or** tag overlap ≥1 | 395/399 (98.997%) | 87/91 (95.60%) | 91/91 (100%) | 33.38 | 30.95% |

In this exact-token run, at the prespecified 99% development all-gold threshold, **no tested filter
that removes sessions qualifies**. The selected baseline is therefore all
indexed sessions. The broadest nontrivial option, body-or-tag overlap ≥1, falls just
below the threshold on development and misses four additional all-gold cases
on test. It does retain at least one gold session in every evaluated query.

All eight all-gold misses for that broadest option have multiple annotated
gold sessions. It retains all gold sessions for 144/144 development and 29/29
test queries with a single gold session. Among queries with multiple gold
sessions, the corresponding counts are 251/255 and 58/62. Thus, a filter can
look strong under any-gold recall while still discarding evidence required for
a multi-session answer.

The complete [retention curve](../artifacts/evaluation_results/session_filtering/qwen3-small_v6_s_cleaned/retention_curve.csv),
[question-type and gold-count breakdown](../artifacts/evaluation_results/session_filtering/qwen3-small_v6_s_cleaned/subgroup_curve.csv),
and generated per-query candidate sets at
`artifacts/evaluation_results/session_filtering/qwen3-small_v6_s_cleaned/per_query_all_configs.csv`
are saved with the run. The per-query file includes the missed gold session
IDs for failure analysis. The exact-token selected configuration provides no
candidate reduction, so it is a ceiling rather than a useful frozen input for
ranking.

## Shared morphology follow-up

Tag reuse already used conservative plural forms and a small set of controlled
word families to find related tags. The session filter now uses that shared
comparison logic, extended to regular `-ing` forms. Original words remain in
the token set. Derived generic roots such as `activities` → `activity` cannot
create a new match on their own, since that would admit many unrelated notes.
The exact-token behavior remains available for reproducing the first run.

| Filter (overlap ≥1) | Dev all gold | Dev ≥1 gold | Test all gold | Test ≥1 gold | Mean test candidates | Mean test reduction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Body | 396/399 | 399/399 | 88/91 | 91/91 | 34.43 | 28.79% |
| Tags | 381/399 | 395/399 | 85/91 | 89/91 | 18.03 | 62.64% |
| Body or tags | 397/399 | 399/399 | 88/91 | 91/91 | 34.85 | 27.92% |

These are the morphological results; the preceding table preserves the exact
baseline. Retaining at least one gold session is useful for diagnosing whether
the filter found any relevant evidence, but it cannot establish that a
multi-session answer remains possible. A ranker cannot recover a gold session
that filtering discarded, so all-gold retention remains the selection measure.

The shared normalization recovers the three clear word-form tag misses in the
held-out cases: `museums`/`museum`, `listen`/`listening`, and `cows`/`cow`.
Six of the nine originally missed tag cases still lack full gold coverage.
Some require a semantic relation such as `siblings` ↔ `sisters`/`brother`;
others have annotated conversation fragments with no direct query cue.

With morphological matching, the smallest filter meeting the 99% development
target is **body overlap ≥1**. It retains 396/399 development and 88/91 test
queries with all gold sessions, with a mean of 34.43 test candidates versus
48.46 indexed sessions (28.79% fewer). The test result remains below 99%.
This follow-up used the same split after its original test failures were
inspected, so the held-out numbers are descriptive rather than an unbiased
final estimate. It remains subject to the v6 source-normalization caveat above.
The complete [morphological run](../artifacts/evaluation_results/session_filtering/qwen3-small_v6_s_cleaned_morphological/summary.json)
and generated per-query candidates at
`artifacts/evaluation_results/session_filtering/qwen3-small_v6_s_cleaned_morphological/per_query_all_configs.csv`
are saved separately from the exact-token baseline.

## Next filter iteration

Investigate why related gold sessions separate under broad token matching and
test a session-group expansion rule or another recall-oriented candidate
generator. The current held-out failures have been inspected, so a fresh
evaluation split or a separate corpus is needed for an unbiased final test.
The first fixed-ranker comparison is in the
[session-ranking report](longmemeval_v6_session_ranking_report.md).

## Reproduction

```bash
python -m src.evaluations.evaluate_session_filter \
  --dataset benchmark/longmemeval/longmemeval_s_cleaned.json \
  --corpus-root data/four_pass_ingestion/longmemeval/longmemeval_s_cleaned/tag_graph/openai/qwen3-small \
  --output-dir artifacts/evaluation_results/session_filtering/qwen3-small_v6_s_cleaned \
  --target-recall 0.99 --test-fraction 0.2 --max-overlap 5 \
  --normalization exact
```

For the follow-up, use the same command with `--normalization morphological`
and output directory
`artifacts/evaluation_results/session_filtering/qwen3-small_v6_s_cleaned_morphological`.
