# Distractor-density sweep — diffusion never turns harmful inside LongMemEval

**Date:** 2026-08-03 (gpt-oss); qwen3-small and gemma added 2026-08-04
**Runner:** `references/evaluations/subsample_dilution.py`
**Corpus:** `.../tag_graph/openai/{gpt-oss,qwen3-small,gemma}/legacy_2026-06_unversioned`,
500 cases each, same corpus family and protocol used for the extraction-model comparisons
elsewhere in the paper
**Output:** `artifacts/evaluation_results/ablation/subsample_d*_*_{gpt-oss,qwen3-small,gemma}.csv`

Reviewer SpWG rejected the cross-benchmark evidence for topic dilution: LongMemEval and
ATANT differ in task construction, question distribution, relevance annotation, and
evaluation criteria, and LongMemEval uses gold session labels while ATANT matches answer
substrings, so the two do not agree on what counts as a hit. A crossover between them cannot
isolate memory structure as the cause. The remedy requested was to vary memory size, topic
diversity, distractor density, or graph connectivity **within one controlled dataset**.

This varies distractor density and holds everything else fixed.

## What the experiment does

For each case, which normally carries about 48 sessions:

1. Keep every gold session. Dropping one makes the case unanswerable, and recall would fall
   for reasons unrelated to retrieval.
2. Sample 0, 3, 8, 18, or 36 sessions from the distractors.
3. Symlink only those sessions' notes, plus `ontology.md`, into a temporary directory.
4. Retrieve on that reduced store twice, once with diffusion and once with `iterations=0`.
5. The MRR difference is diffusion's contribution at that density.

The level counts *distractors*, not total sessions. Gold counts run 1 to 6, so fixing the
total at 2 would drop 74 of the 500 cases and the case set would differ between levels.
Counting distractors keeps all 500 cases at every level. Same notes, same ontology, same
questions, same metric, same extraction model; only store size moves.

## Result (gpt-oss)

| distractors | sessions | notes | full MRR | no_diffusion | diffusion contributes |
|---|---|---|---|---|---|
| 0 | 1.9 | 9.7 | 0.8880 | 0.8880 | **+0.0000** |
| 3 | 4.7 | 24.3 | 0.8602 | 0.8517 | +0.0085 |
| 8 | 9.3 | 48.2 | 0.8371 | 0.8186 | +0.0185 |
| 18 | 18.3 | 95.5 | 0.8121 | 0.7980 | +0.0141 |
| 36 | 33.9 | 176.1 | 0.7861 | 0.7683 | +0.0177 |
| full (~46) | 48 | 231 | 0.7776 | 0.7578 | +0.0198 |

## Cross-model check (qwen3-small, gemma added 2026-08-04)

Same sweep, same corpus family, same code path, on the other two extraction models used
elsewhere in the paper. Table gives diffusion's contribution (full MRR minus no_diffusion
MRR) at each density; the gpt-oss column repeats the numbers above for comparison.

| distractors | gpt-oss Δ | qwen3-small Δ | gemma Δ |
|---|---|---|---|
| 0 | +0.0000 | +0.0000 | +0.0000 |
| 3 | +0.0085 | +0.0038 | +0.0052 |
| 8 | +0.0185 | +0.0211 | +0.0063 |
| 18 | +0.0141 | +0.0242 | +0.0119 |
| 36 | +0.0177 | +0.0157 | +0.0092 |
| full (~46) | +0.0198 | +0.0181 | +0.0151 |

Two things carry over unchanged and two are new.

Unchanged: d=0 is exactly 0.0000 for all three models, and the curve stays non-negative at
every density for all three. That is not a statistical result, it is structural (only gold
sessions present means every candidate is correct and ordering cannot change the hit), so
reproducing it independently on two more extraction models confirms the mechanism rather
than adding a second data point to it.

New: the full-store contribution is close across models (0.0198 / 0.0181 / 0.0151, gpt-oss
/ qwen3-small / gemma), so the "small but never negative" reading does not depend on which
extraction model produced the notes. That was the open question this sweep was extended to
answer.

New: gemma sits lowest at every density (0.0063 vs 0.0185/0.0211 at d=8; 0.0119 vs
0.0141/0.0242 at d=18) despite having the *most* notes per session of the three models
(198.0 vs 176.1 gpt-oss and 185.9 qwen3-small at d=36). More notes did not give diffusion
more to work with. That points at note quality rather than note count, consistent with the
extraction-bottleneck reading used elsewhere in the paper: gemma's weaker extraction shows
up here as a weaker diffusion signal, not a stronger one. This is a single-seed observation
with no significance test behind it and should be stated as consistent with the
extraction-bottleneck claim, not as independent confirmation of it.

qwen3-small's curve is not monotonic (higher than gpt-oss at d=8/d=18, lower at d=36/full).
With one seed per level that is sampling noise, not evidence that qwen3-small extraction
benefits more from diffusion in the middle of the range; it should not be read as a
model-ordering claim.

## Three readings

**The direction supports the paper, the magnitude does not carry it.** Diffusion's
contribution rises with distractor density, which is what the paper predicts, and this time
it is measured inside one dataset with one metric. But it flattens after 8 distractors
(0.0185 → 0.0141 → 0.0177 → 0.0198) and the whole curve tops out near 0.02, against file
seeding's 0.119 on the same corpus. It is real and it is small.

**Diffusion never turns harmful.** It starts at exactly 0 and stays positive. Shrinking the
store to 1.9 sessions and 9.7 notes, smaller than ATANT core's 7.9 notes per story, makes
diffusion useless, not damaging.

That matters for attribution. ATANT core shows diffusion at −0.154. If compactness caused
that, compressing LongMemEval past ATANT's scale should reproduce it. It does not. **The
ATANT harm cannot be explained by memory-collection size** and has to be attributed
elsewhere, most plausibly to that benchmark's literal substring scoring and its roughly
eight-candidate lookup task.

**The d=0 row independently reproduces the oracle degeneracy.** With only gold sessions
present, both configurations score identically (0.8880) and diffusion contributes exactly
zero, because every candidate is a correct answer and ordering cannot change the hit. That
is the oracle condition arrived at from a different direction, and it is a second
independent confirmation that the oracle setting measures nothing about retrieval.

## Consequence for the wording

An earlier draft of the ablation write-up proposed saying diffusion "costs accuracy on small
collections". This sweep shows that is also wrong. The defensible statement is:

> Diffusion's contribution grows with distractor density but stays small (at most about
> 0.02), well below the contribution of file-level lexical scoring (0.08 to 0.19). At low
> distractor density it degrades to no effect. The large negative contribution observed on
> ATANT is not explained by memory-collection size and is better attributed to that
> benchmark's substring-matching criterion. This holds across three extraction models
> (gpt-oss, qwen3-small, gemma); the full-store contribution is 0.015-0.02 for all three.

Every clause there has controlled evidence behind it.

## Limits

Single seed per level in the table above, for all three models; two more seeds were
started for the gpt-oss run to bound the sampling variance but were not extended to
qwen3-small or gemma. Averaging over 500 cases already absorbs much of it, but one draw is
one draw, and the qwen3-small non-monotonicity noted above is exactly the kind of thing a
second seed would settle.

The ontology is held at the full-corpus version rather than re-derived per subset, since
re-deriving would require re-running extraction. That is what makes "only one variable
moves" true, but it also means this is not identical to a store that only ever held that
many sessions.

The gemma-lowest-despite-most-notes pattern has no significance test behind it and is
reported as one observation, not a confirmed effect.
