# LoCoMo ingestion quality estimate

## Executive conclusion

The three completed corpora have excellent **storage and source-fidelity
quality**, but only moderate **retrieval-ready semantic quality**.

- Every model produced one readable note for every one of the 5,882 source
  dialogue units, and every stored note body exactly matches the rendered source
  dialogue. There is no broad data-loss problem.
- Every one of the 70,961 accepted cached concepts across the three models has
  evidence that matches its designated source text. There is no detected
  accepted-concept hallucination under the pipeline's contiguous-evidence
  contract.
- Final tag quality is less healthy. Between 75% and 86% of each model's unique
  tags occur only once. This fragments the ontology and makes exact/token tag
  retrieval hard.
- Gemma is the best corpus **for the current production retriever**. On the 1,536
  answerable LoCoMo questions with positive evidence, Gemma has 34.57% tag-only
  Hit@5, Qwen3-small has 22.40%, and GPT-OSS has 15.04%.
- GPT-OSS has the strongest direct extraction-recall proxies, not the weakest:
  its tags overlap a gold answer token on 68.90% of annotated evidence turns,
  compared with 67.71% for Qwen and 63.56% for Gemma. GPT-OSS performs poorly
  at retrieval because it emits the most tags and the least reusable vocabulary,
  and the current ranker does not handle that representation well.
- Retrieval is demonstrably responsible for a large portion of the errors. Of
  the tag-only top-5 misses, a gold note is already present at ranks 6–40 for 466
  Gemma questions, 473 Qwen questions, and 404 GPT-OSS questions.
- There are also real ingestion failures. Gold-evidence turns were marked
  `system/no_memory_worthy_content` 40 times by Gemma, 10 by Qwen, and twice by
  GPT-OSS. Almost all contain non-speaker question vocabulary in the preserved
  body, so they are strong false-empty review candidates.

The practical recommendation is to use **Gemma with `tag_graph_tfidf`** among
the three existing corpora. For the next ingestion run, do not simply choose the
model that emits the most concepts. First fix tag reuse/canonicalization and the
retrieval scoring interface; otherwise GPT-OSS's higher extraction coverage is
converted into worse retrieval.

## Scope and snapshot

This report evaluates the local data snapshot:

```text
benchmark: benchmark/locomo/data/locomo10.json
data root: data/four_pass_ingestion/locomo/locomo10/tag_graph/openai
data repository commit: 49d0b9cdaec0e8cabd02493353b4d2cfea93a1dc
evaluation date: 2026-08-12 (America/Los_Angeles)
models: gemma, qwen3-small, gpt-oss
```

The analysis covered:

| Unit | Count |
| --- | ---: |
| Conversations | 10 |
| Source dialogue units per model | 5,882 |
| Final notes across three models | 17,646 |
| All QA questions | 1,986 |
| Categories 1–4 questions | 1,540 |
| Categories 1–4 questions with positive evidence | 1,536 |
| Positive evidence assignments | 2,363 |
| Category 5 unanswerable/adversarial questions | 446 |

Four category-3 questions have no evidence IDs and are excluded from positive
retrieval scoring. Category 5 is also excluded rather than incorrectly treating
the absence of a gold document as a retrieval miss. Three evidence assignments
refer to source IDs that do not exist in the canonical interactions; these are
benchmark annotation defects, not ingestion omissions:

- `conv-42_q59`: `D10:19`;
- `conv-42_q89`: `D`;
- `conv-47_q39`: `D4:36`.

The final corpora came from resumed production runs, not clean one-shot model
experiments. GPT-OSS was generated before the later contract fixes, Qwen reused
5,878 earlier units, and Gemma reused 3,795 earlier units. The results rank the
**observed corpora**, but do not establish a causal base-model leaderboard.

## How ingestion was evaluated without retrieval

The read-only analyzer in `src/evaluations/ingestion_quality.py` evaluates the
ingestion artifacts directly. It does not call an answer model and does not
infer ingestion quality solely from QA retrieval.

It checks:

1. one-to-one source/note coverage;
2. exact preservation of the rendered source dialogue body;
3. note parsing, tag syntax, duplicates, ontology membership, and manifests;
4. cached extraction status and evidence grounding;
5. final tag volume, reuse, depth, and `no_memory_worthy_content` decisions;
6. lexical question/answer signal in the annotated gold-evidence tags; and
7. paired agreement between models on the same 5,882 source units.

For question-token coverage, conversation participant names are removed. This
prevents a tag such as `person/caroline` from receiving credit merely because a
question also says “Caroline.” Answer tokens retain names because a person's
name can itself be the answer.

This is still a lexical proxy, not semantic adjudication. It is useful as a
lower-cost full-corpus estimate and is reported separately from retrieval.

## Ingestion-only results

### Structural integrity and source fidelity

| Measure | Gemma | Qwen3-small | GPT-OSS |
| --- | ---: | ---: | ---: |
| Resolved notes / expected | 5,882 / 5,882 | 5,882 / 5,882 | 5,882 / 5,882 |
| Exact source-body matches | 100.00% | 100.00% | 100.00% |
| Note parse failures | 0 | 0 | 0 |
| Invalid placeholder-component paths | 6 | 0 | 2 |
| Tag uses absent from ontology | 6 | 0 | 0 |
| Exact duplicate `(category, tag)` uses | 0 | 0 | 0 |
| Ontology parse failures | 0 | 0 | 0 |
| Manifest disagreements | 0 | 0 | 0 |

All three corpora pass the core storage and source-fidelity gate. The remaining
integrity defects are localized:

- One Gemma preference index has five components:
  `preference/media/show/that/character_world_realization` on `conv-43/D17:11`.
  This is a Python-derived `preference/<base-tag>` index over a valid
  four-component semantic tag. The graph explicitly supports this form, so it
  is not counted as a malformed model-generated path.
- Gemma emitted six tags absent from their case ontology. All have suspicious
  `/none` endings, including `experience/fishing/none`,
  `record/jam_sessions/none`, and `activity/hiking_recent/none`. The production
  graph warns and skips these tags.
- GPT-OSS emitted two ontology-resolved but semantically invalid placeholder
  paths: `reason/unknown` and `person/unknown`.
- All models have zero exact duplicate `(category, tag)` assignments. A path can
  intentionally appear in multiple 5W categories when Pass 4 merges candidates
  from different source categories; that is category provenance, not an exact
  duplicate.
- One legitimate Qwen filename contains the word `manifestation`. The shared
  note-source resolver rejects every filename containing the substring
  `manifest`, so it initially appeared unresolved. Resolving by its canonical
  date/ordinal prefix proves that the note exists and maps correctly to
  `conv-50/D13:14`. This is an evaluator/resolver bug, not missing Qwen data.

### Pass-1 extraction and evidence grounding

| Measure | Gemma | Qwen3-small | GPT-OSS |
| --- | ---: | ---: | ---: |
| Accepted concepts | 17,148 | 23,276 | 30,537 |
| Accepted concepts with matching source evidence | 100.00% | 100.00% | 100.00% |
| `success` source turns | 4,313 | 5,077 | 5,672 |
| `success_empty` source turns | 1,553 | 686 | 125 |
| `partial_success` source turns | 16 | 119 | 85 |
| Raw concepts rejected as hard-invalid | 17 | 140 | 98 |
| LLM evidence repairs | 50 | 271 | 51 |
| Full extraction retries | 0 | 3 | 0 |

The 100% grounding result means every **accepted** concept's evidence can be
found in its associated source unit. It does not prove that all important facts
were extracted, or that normalization and final tagging preserved every nuance.

The models have visibly different extraction policies:

- Gemma is selective: 26.40% of source units end as `success_empty`/no-memory.
- Qwen is intermediate: 11.66% are no-memory.
- GPT-OSS is recall-heavy: only 2.13% are no-memory and it emits 78% more
  accepted concepts than Gemma.

### Gold-evidence semantic coverage proxy

| Measure over 2,363 evidence assignments | Gemma | Qwen3-small | GPT-OSS |
| --- | ---: | ---: | ---: |
| Non-participant question-token overlap in final tags | 57.55% | 61.74% | 62.34% |
| Gold-answer-token overlap in final tags | 63.56% | 67.71% | 68.90% |
| Question or answer overlap | 83.41% | 85.78% | 86.63% |
| Evidence turns tagged no-memory | 40 | 10 | 2 |
| Evidence-turn no-memory rate | 1.69% | 0.42% | 0.08% |

This direct proxy says GPT-OSS retains the most surface-level answer signal,
followed by Qwen, then Gemma. It is deliberately not called semantic accuracy:
synonyms can be correct without overlapping, while a shared generic word can
overstate coverage.

The no-memory evidence turns are a stronger review set. For example, Qwen marks
`conv-26/D2:15` empty even though the source says:

> You're doing something amazing! Creating a family for those kids is so
> lovely. You'll be an awesome mom!

That turn is annotated evidence for “What does Melanie think about Caroline's
decision to adopt?” and should retain sentiment/adoption tags. Gemma makes the
same empty decision on this turn. Other clear Gemma examples include a statement
that a charity race raised mental-health awareness (`conv-26/D2:2`) and that Jon
is excited for opening night (`conv-30/D15:7`).

Gold evidence is imperfect and sometimes points at conversational context rather
than a self-contained answer, so the counts are review candidates rather than
40/10/2 proven errors. However, 38 of 40 Gemma assignments, all 10 Qwen
assignments, and both GPT-OSS assignments contain non-participant question terms
in the preserved body. The difference is too large to dismiss as annotation
noise alone.

### Final tag and ontology behavior

| Measure | Gemma | Qwen3-small | GPT-OSS |
| --- | ---: | ---: | ---: |
| Mean tags per note | 3.30 | 4.51 | 5.27 |
| Unique tags | 9,282 | 16,009 | 17,722 |
| Unique tags used exactly once | 75.38% | 81.71% | 85.74% |
| Assignments per unique tag | 2.09 | 1.66 | 1.75 |
| Non-empty notes with a `who` tag | 64.03% | 72.59% | 92.83% |
| Non-empty notes with a `what` tag | 94.34% | 97.69% | 93.52% |

The dominant ingestion-quality problem is ontology fragmentation. A reusable
tag graph should consolidate comparable facts under shared paths. Instead, most
unique paths occur once, especially for GPT-OSS. GPT-OSS's high `who` coverage
and large tag count do not compensate for this lack of reuse.

The models also disagree heavily on identical inputs:

| Pair | Mean exact-tag Jaccard | Exact tag-set match |
| --- | ---: | ---: |
| Gemma / Qwen | 0.208 | 11.27% |
| Gemma / GPT-OSS | 0.104 | 1.79% |
| Qwen / GPT-OSS | 0.117 | 0.78% |

Agreement is not ground truth, but these values show that ontology construction
is not converging on a stable canonical representation.

## Retrieval-mediated evaluation

### Setup and fair denominator

The primary run uses production `tag_graph`, which scores extracted tags and
does not score note bodies. Results were retained through rank 40 so a top-5
miss can be distinguished from a complete failure to surface the gold note.

The paired secondary run uses `tag_graph_tfidf`, which adds lexical TF-IDF over
the unchanged note body. It is a hybrid test, not a pure body-only baseline.
Because all three note bodies are exact source copies, a hybrid rescue shows
that usable source content exists and that tags/tag scoring failed to expose it
on their own.

The CLI headline includes all 1,986 questions, including 446 category-5 items
with no positive evidence. Those printed headline recalls are not used here.
The tables below are recomputed over the 1,536 positive-evidence questions only.

### Overall results

| Positive-evidence metric | Gemma | Qwen3-small | GPT-OSS |
| --- | ---: | ---: | ---: |
| Tag-only Hit@1 | 13.48% | 6.90% | 5.40% |
| Tag-only Hit@3 | 26.76% | 17.12% | 11.20% |
| Tag-only Hit@5 | **34.57%** | 22.40% | 15.04% |
| Tag-only mean evidence Recall@5 | **29.88%** | 18.46% | 12.33% |
| Tag-only complete evidence @5 | **26.43%** | 15.89% | 10.74% |
| Tag-only Hit@40 | **64.91%** | 53.19% | 41.34% |
| Tag-only MRR@40 | **0.235** | 0.148 | 0.107 |
| Hybrid Hit@5 | **39.32%** | 25.26% | 17.25% |
| Hybrid mean evidence Recall@5 | **34.20%** | 21.16% | 14.14% |
| Hybrid complete evidence @5 | **30.47%** | 18.42% | 12.37% |

Gemma wins every retrieval measure by a wide margin and is also stable across
conversations: tag-only Hit@5 ranges from 29.3% to 42.0%, with a conversation
macro-average of 34.86%. Qwen ranges from 14.1% to 37.0% (macro 23.31%), and
GPT-OSS from 6.7% to 24.7% (macro 15.64%). The ranking is therefore not caused
by one unusually favorable conversation.

### Results by LoCoMo question type

| Tag-only Hit@5 | Multi-hop (1) | Temporal (2) | Open-domain (3) | Single-hop (4) |
| --- | ---: | ---: | ---: | ---: |
| Gemma | **33.33%** | **38.63%** | **27.17%** | **34.24%** |
| Qwen3-small | 26.95% | 24.61% | 23.91% | 19.86% |
| GPT-OSS | 17.73% | 16.82% | 19.57% | 12.96% |

Gemma is best in every category. Multi-hop mean evidence Recall@5 is much lower
than Hit@5—15.14% for Gemma, 10.41% for Qwen, and 6.58% for GPT-OSS—because
finding one supporting note is not sufficient to retrieve all hops.

### Error attribution

Each tag-only top-5 miss is assigned to a mutually exclusive diagnostic bucket:

- **rank 6–40:** the gold note is in the tag result set but is ranked too low;
- **tag scoring/candidate:** the gold tag shares non-participant question terms
  but still does not appear by rank 40;
- **query/tag vocabulary boundary:** the gold tag reflects an answer term but
  not the question vocabulary;
- **likely ingestion tag loss:** source-body signal is absent from the gold tags,
  or the body-aware hybrid retrieves a note absent from the tag top 40;
- **context/unassessable:** neither the evidence body nor tags have sufficient
  lexical signal to assign blame safely.

| Attribution among tag-only top-5 misses | Gemma (1,005) | Qwen (1,192) | GPT-OSS (1,305) |
| --- | ---: | ---: | ---: |
| Gold note at ranks 6–40: retrieval ranking | 466 (46.37%) | 473 (39.68%) | 404 (30.96%) |
| Tag signal exists but absent by rank 40: scoring/candidate | 213 (21.19%) | 465 (39.01%) | 633 (48.51%) |
| Query/tag vocabulary boundary | 221 (21.99%) | 179 (15.02%) | 198 (15.17%) |
| Likely ingestion tag-signal loss | 79 (7.86%) | 44 (3.69%) | 36 (2.76%) |
| Benchmark context or lexical test unassessable | 26 (2.59%) | 31 (2.60%) | 34 (2.61%) |

The first row is the strongest clean separation: those 1,343 misses across
models are retrieval cutoff/ranking failures, because the gold note was ingested
and the tag retriever itself surfaced it below rank 5.

The second and third rows are an ingestion/retrieval interface boundary rather
than pure model failure. For GPT-OSS, 79.46% of top-5 misses still have direct
question-token signal in the gold tags or a gold rank of 6–40. Its facts and
tags exist; the scorer is overwhelmed by many fragmented, similarly matching
paths. Better canonicalization during ingestion and better scoring during
retrieval are both valid remedies.

The paired hybrid provides another concrete check:

| Hybrid effect | Gemma | Qwen3-small | GPT-OSS |
| --- | ---: | ---: | ---: |
| Absolute Hit@5 gain | +4.75 points | +2.86 points | +2.21 points |
| Tag top-5 misses rescued by hybrid | 79 | 49 | 35 |
| Rescue rate among tag misses | 7.86% | 4.11% | 2.68% |

Hybrid retrieval improves all three corpora, but it does not erase their large
gap. The current hybrid score gives tags substantial influence; it should not be
interpreted as an upper bound for a well-tuned body or embedding retriever.

### Concrete examples of separated errors

**Clear ingestion false-empty:** Qwen's `conv-26/D2:15` retains the full adoption
encouragement text but emits only `system/no_memory_worthy_content`. Retrieval
cannot obtain a meaningful tag signal from that representation. Gemma makes the
same decision.

**Clear retrieval cutoff/ranking failure:** for “When is Melanie planning on
going camping?” Gemma's gold note has `activity/camping` and
`temporal/next_month`, but it ranks 16. The information is present; top-5 ranking
causes the miss.

**Retrieval/query normalization problem:** for “When did Caroline go to the
LGBTQ support group?” Qwen's gold note has
`event/attended_lgbtq_support_group` and `temporal/yesterday`, yet is absent from
the top 40. GPT-OSS similarly has `activity/attend_lgbtq_support_group` and
`time/yesterday`. The question asks for the resolved calendar date, while the
tags retain relative time. This needs temporal query/date normalization and
better weighting; it is not missing source content.

**Ingestion information loss:** for “When did Melanie paint a sunrise?” Gemma's
gold note is tagged `artwork/painting_sunset_lake`. The associated caption itself
says sunset, while the benchmark says sunrise/2022. This case is partly benchmark
or image-caption ambiguity and is correctly left out of hard automatic blame.

## Quality estimate by model

### Gemma

Gemma is the best **deployed retrieval corpus** of the three. It uses the
smallest, most reusable tag vocabulary and achieves 12.2 points more tag-only
Hit@5 than Qwen. Its weakness is aggressive empty selection: 1,553 notes are
marked no-memory, including 40 gold-evidence assignments. It also has the only
ontology-orphan defects and six invalid placeholder paths.

Estimate: excellent source integrity, high extraction precision under the
evidence contract, moderate extraction recall, and the best—but still only
moderate—retrieval readiness.

### Qwen3-small

Qwen is the middle option. It retains more answer-token signal and makes fewer
false-empty candidates than Gemma, but creates 72% more unique tags and has a
much higher singleton rate. Its tag-only Hit@5 is 22.40%, and 78.69% of its
top-5 misses are attributable to rank 6–40 or existing question signal that is
not ranked by 40.

Estimate: excellent source integrity, good extraction recall, weak-to-moderate
canonical tag quality, and weak retrieval readiness with the current scorer.

### GPT-OSS

GPT-OSS is the clearest demonstration that extraction and retrieval must be
separated. It emits the most grounded concepts, has the fewest empty decisions,
and has the highest direct QA tag-signal coverage. It nevertheless produces
17,722 unique tags, 85.74% singletons, and only 15.04% tag-only Hit@5. It is not
failing mainly because facts were never captured; it is failing because the
captured representation is too fragmented and poorly ranked.

Estimate: excellent source integrity, the strongest surface extraction recall,
poor ontology consolidation, and poor retrieval readiness with the current tag
retriever.

## Recommended changes, in priority order

1. **Make canonical reuse a Pass-3/4 objective and validation metric.** Penalize
   needless new paths when an existing semantically equivalent path exists.
   Track singleton creation per case during ingestion, not only after the run.
2. **Add a semantic no-memory guard.** **Implemented for future runs on
   2026-08-12.** Before accepting
   `no_memory_worthy_content`, reject the decision when grounded candidates,
   named actions, preferences, temporal statements, sentiment about a tracked
   entity, or useful image captions are present. The 52 gold-evidence
   assignments identified here are a regression set. Implementation details,
   reason codes, and rerun requirements are documented in
   `docs/tag_ingestion_quality_assessment.md`.
3. **Use body-aware retrieval by default while tag quality is improved.** The
   existing `tag_graph_tfidf` improves every corpus. Tune its tag/body weights
   on positive evidence rather than relying on current defaults.
4. **Improve temporal retrieval.** Index both relative expressions and resolved
   dates derived from note metadata. Normalize query dates and temporal intent,
   and do not require “when” questions to lexically match `yesterday` or
   `next_month` tags.
5. **Strengthen final validation.** Reject model-generated semantic tags deeper
   than four levels, placeholder components such as `/none`, and tags absent
   from the final ontology. Validate Python-derived preference indexes against
   their semantic base path while preserving deliberate cross-category
   provenance.
6. **Fix filename exclusion in the shared note resolver.** Exclude the exact
   manifest filename instead of every slug containing `manifest`, so words such
   as `manifestation` cannot hide a valid note from evaluation.
7. **Preserve candidate-to-final-tag lineage.** Store accepted candidate IDs,
   category, mapped canonical path, prune/merge reason, and final emitted path in
   a compact trace. Current caches prove Pass-1 grounding but cannot always show
   exactly where a fact was lost or distorted in Pass 3/4.
8. **Add a pure body-only and embedding baseline.** The current hybrid is useful
   but cannot isolate tag value. A body-only baseline will reveal whether tags
   improve retrieval beyond the exact source text or currently make it worse.

## Limitations

- This is an estimate over all deterministic artifacts and retrieval outcomes,
  not the planned 450-output blinded human audit.
- Lexical question/answer overlap is a proxy. It misses valid paraphrases and can
  credit coincidental overlap.
- LoCoMo evidence annotations contain at least three nonexistent source IDs and
  sometimes rely on surrounding conversational context.
- The hybrid is tag plus TF-IDF, not a pure body-only oracle.
- No answer-generation model was run. That avoids confounding ingestion with an
  answer model, but this report does not measure final answer F1 or category-5
  abstention.
- The retriever uses time-sensitive recency logic; this evaluation ran on
  2026-08-12. Future reruns should pin the effective evaluation date.
- The resumed-run provenance prevents clean causal claims about base models and
  the later pipeline fixes.

## Reproduction and artifacts

The ingestion-only analysis was generated with:

```bash
python -m src.evaluations.ingestion_quality \
  --dataset benchmark/locomo/data/locomo10.json \
  --data-root data/four_pass_ingestion/locomo/locomo10/tag_graph/openai \
  --output-json artifacts/ingestion_evaluation/locomo_49d0b9cda/ingestion_quality.json \
  --output-turns-csv artifacts/ingestion_evaluation/locomo_49d0b9cda/ingestion_turns.csv
```

Each model's tag-only retrieval used `--retrieval-only --k 40
--retrieval-depth 40`. Each hybrid run used `--method tag_graph_tfidf
--retrieval-only --k 5 --retrieval-depth 5`. The attribution analyzer in
`src/evaluations/ingestion_retrieval_attribution.py` joins those results to gold
evidence and writes the per-question labels summarized above.

Machine-readable outputs are under:

```text
artifacts/ingestion_evaluation/locomo_49d0b9cda/
```

Key summary SHA-256 hashes are:

| Output | SHA-256 |
| --- | --- |
| `ingestion_quality.json` | `ecd6d54805b523abf57e7ad95aed47c799108599ec7778b25e8ed4ee185ed716` |
| `gemma_attribution.json` | `1845d35b52fde43e0dfdfc3fb00e352a171ab64ca43fb62b5766edad4f2be5b5` |
| `qwen3-small_attribution.json` | `3952ea43fe067daf5cb09f76154f3935f8ea7afb1117e683ff4c9c178efaecd1` |
| `gpt-oss_attribution.json` | `cfc4e985db6947866115a3e03f928bd2944d4cefd85bd874007ebe895925dd17` |

The analysis helpers have focused tests in
`tests/evaluations/test_ingestion_quality_analysis.py`.
