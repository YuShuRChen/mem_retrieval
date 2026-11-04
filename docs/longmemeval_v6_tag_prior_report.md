# Preliminary LongMemEval v6 two-tier retrieval test

## Question and setup

Does giving tag-matched sessions an initial ranking advantage help after a
body-token fallback rescues sessions without a matching tag? The candidate set
is the union of the two filters: first tag matches, then body matches not
already found through tags. This is the same candidate set as the earlier
body-or-tag filter; only the ranking order changes.

The experiment uses the frozen Qwen3-small LongMemEval-S-cleaned v6 notes and
the same 490 evaluable cases as the [filtering study](longmemeval_v6_session_filter_report.md):
399 development and 91 previously inspected test queries. Ten cases with
substantive user turns skipped by the v6 adapter are excluded. Gold session IDs
are used to evaluate ranks and select a bonus on development, never to score a
session.

> Some LongMemEval session fragments are assistant-first or otherwise non-alternating. The v6 normalization assumed user-first alternating turns, so role attribution and note coverage for those fragments are imperfect. We report the frozen v6 result as preliminary and will provide a role-aware rerun.

For each case, the fixed session ranker sums body- and tag-word IDF matches
across all indexed sessions. The two-tier variant divides that score by the
maximum score in the full case and adds a constant bonus to any session that
passed the tag filter. Positive bonuses through 0.8 give tags a soft priority;
1.2 forces every tag-matched candidate ahead of every body-only candidate.
The same morphological matching is used by the filters and ranker. Scores do
not change with the candidate set. A bonus of 0 reproduces the previous
body-or-tag baseline.

## Results

The union keeps 35.64 sessions per development query and 34.85 per test query,
versus 48.46 indexed sessions per test query. Its all-gold candidate ceiling
is 397/399 on development and 88/91 on test. The bonus changes ordering, not
candidate coverage.

| Tag bonus | Development all gold @5 | Development all gold @10 | Test all gold @5 | Test any gold @5 |
| ---: | ---: | ---: | ---: | ---: |
| 0 (baseline) | 346/399 | 373/399 | 75/91 | 90/91 |
| 0.05 | 346/399 | 371/399 | 76/91 | 90/91 |
| 0.10 | 346/399 | 371/399 | 76/91 | 90/91 |
| 0.20 | 346/399 | 370/399 | 75/91 | 89/91 |
| 0.40 | 346/399 | 371/399 | 75/91 | 89/91 |
| 0.80 | 346/399 | 371/399 | 75/91 | 89/91 |
| 1.20 (strict tag first) | 346/399 | 371/399 | 75/91 | 89/91 |

Mean reciprocal rank (MRR) uses the position of the **first** annotated gold
session. MRR@5 gives a query zero when no gold session reaches the first five;
full candidate-list MRR uses the first gold position anywhere in the filtered
list. A query needing several sessions can have high MRR while still missing
some required evidence.

| Tag bonus | Development MRR@5 | Development full MRR | Test MRR@5 | Test full MRR |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.91658 | 0.92070 | 0.88040 | 0.88132 |
| 0.05 | 0.91658 | 0.92056 | 0.88095 | 0.88187 |
| 0.10 | 0.91658 | 0.92061 | 0.87766 | 0.87857 |
| 0.20 | 0.91658 | 0.92050 | 0.87546 | 0.87821 |
| 0.40 | 0.91658 | 0.92051 | 0.87546 | 0.87737 |
| 0.80 | 0.91658 | 0.92051 | 0.87546 | 0.87737 |
| 1.20 | 0.91658 | 0.92051 | 0.87546 | 0.87737 |

No bonus improves development MRR@5, and every positive bonus slightly lowers
development full MRR. On the inspected test split, 0.05 raises MRR@5 by
0.00055 because the first gold session for `ccb36322` moves from rank 5 to
rank 4. Strict tag first makes that same gain but moves the only gold session
for `195a1a1b` from rank 2 to rank 11, lowering aggregate MRR.

All bonuses tie on development all-gold@5 and mean gold recall@5. The
prespecified development selection rule therefore picks **zero bonus**. At
top 3, a positive bonus gains one development all-gold case (304 to 305 of
399), but it does not yield a top-5 gain and generally lowers top-10 coverage.
The test split had been inspected in earlier work, so its one-query gain at
0.05 and 0.10 is descriptive, not a basis for tuning.

The provenance of annotated gold sessions explains the limited upside. In
development, 737 gold sessions match both body and tags, 18 match body only,
one matches tags only, and two match neither. In test, the counts are 163,
four, zero, and three. Thus the tag tier rescues just one gold session beyond
body filtering across development and none in test. These counts come from the
generated morphological-filter artifact
`artifacts/evaluation_results/session_filtering/qwen3-small_v6_s_cleaned_morphological/per_query_all_configs.csv`
at one-token overlap; full generated artifacts are intentionally not tracked
in Git.

The small bonus moves the second gold session of `gpt4_fe651585_abs` into the
test top 5. Strict tag first makes the same gain but also pushes the body-only
gold session of `195a1a1b` out of the top 5. This accounts for its unchanged
aggregate all-gold@5 and lower any-gold@5. The generated artifact
`artifacts/evaluation_results/session_ranking/qwen3-small_v6_s_cleaned_tag_prior/per_query.csv`
contains every top-k session list and missed gold ID.

For this frozen v6 corpus and ranker, **tag-first priority is not supported as
the default**. Keeping the body-or-tag union is still useful for candidate
coverage. A different session ranker or better tag generation could change
the result; this test does not measure note-level retrieval or answer quality.
The [run metadata and full metric table](../artifacts/evaluation_results/session_ranking/qwen3-small_v6_s_cleaned_tag_prior/summary.json)
record source and code hashes, every cutoff, and the development selection.

## Reproduction

```bash
python -m src.evaluations.evaluate_tag_prior \
  --dataset benchmark/longmemeval/longmemeval_s_cleaned.json \
  --corpus-root data/four_pass_ingestion/longmemeval/longmemeval_s_cleaned/tag_graph/openai/qwen3-small \
  --output-dir artifacts/evaluation_results/session_ranking/qwen3-small_v6_s_cleaned_tag_prior \
  --bonuses 0 0.05 0.1 0.2 0.4 0.8 1.2 \
  --cutoffs 1 3 5 10 --test-fraction 0.2
```
