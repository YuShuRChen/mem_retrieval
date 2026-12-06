# Frozen TagGraph ranking and context packing

This is the maintained contract for ranking and reader-context construction behind the frozen LongMemEval-S-cleaned Qwen 325 and provisional Gemma 318 QA references. It follows the source on `codex/taggraph-frozen-qa`, base `a6f962c`, the resolved run settings, and the saved contexts. It documents existing behavior and adds no benchmark result. The [candidate contract](taggraph_candidate_filtering.md) defines the unordered note membership supplied to this stage.

## Scorer and normalization order

Both conditions use `lastgold_combined_n50_max30`: default deterministic features, 50% combined-field MiniLM score, then a 30% strongest-candidate-note source-session prior.

1. Build `RankingSignalExtractor` over the **full case note store**. Its document frequencies, average body length, surface/form indexes, and timestamp recency remain full-store statistics.
2. Score the supplied candidate IDs for the original question. The frozen loader supplies neutral admission provenance (every selected note marked tag-reached, tier one), rather than true channel histories.
3. Max-normalize each raw nonnegative signal **over the candidate pool**, using zero for an all-zero signal.
4. Sum the selected deterministic weights, then min–max normalize that sum **over the candidate pool**.
5. Compute original-question/combined-text cosine, then separately min–max normalize **over the candidate pool**. Empty score maps stay empty; constant nonempty maps become all zeros. Nonfinite scores are rejected.
6. Set `base = 0.5 * deterministic + 0.5 * semantic`.
7. Set `final(note) = 0.7 * base(note) + 0.3 * max(base(other))`, where `other` ranges only over **admitted notes in the same source session**.
8. Sort by descending final score, breaking ties by lexicographic note ID.

The optional `selected_ranking_scores()` helper min–max normalizes after the session prior, preserving ordering and ties. Alternative candidate pools require recomputing their signal maxima, channel normalization, and session maxima; filtering an all-note ranking is not an equivalent intervention. No general graph search, topology score, hard tier sort, or later soft-tier prior is active.

## Deterministic weights and definitions

The group shares are 25% body lexical, 25% tag, and 50% structured features. Weights below apply after per-signal candidate-pool max normalization and before deterministic-channel min–max normalization.

| Feature | Weight | Definition |
| --- | ---: | --- |
| `body_idf` | 0.1000 | IDF-weighted original-query-term body coverage under comparison forms. |
| `bm25` | 0.0875 | Exact-surface body BM25, k1=1.5, b=0.75; full-store average length and document frequency. |
| `exact_rare_term` | 0.0375 | Distinct query surface-token coverage, weighted by shared body-or-tag surface IDF. |
| `phrase_match` | 0.0125 | Distinct adjacent query surface-token pairs also present in the body. |
| `focus` | 0.0125 | Matched query-term count divided by square root of body surface-token length (length floor one). |
| `tag_idf` | 0.1625 | IDF-weighted original-query-term tag coverage. |
| `tag_specificity` | 0.0625 | Maximum matched stored-path depth divided by five, capped at one. |
| `facet_match` | 0.0250 | Any overlap between inferred question facets and note facets. |
| `entity_match` | 0.1250 | Query uppercase/noninitial-capitalized entity-word coverage in body or tags, excluding question words/months. |
| `date_match` | 0.1250 | Query month/weekday/1-,2-,4-digit date-token coverage in body/tags plus source year/day/full month/weekday. |
| `concept_proximity` | 0.1250 | Present-term coverage times density of the smallest body window spanning all present terms, with density capped at one; zero for fewer than two present/query terms. |
| `status_match` | 0.0625 | Query-indicated status categories also present in the body, under fixed planned/completed/canceled/denied/hypothetical cue sets. |
| `supersession` | 0.0625 | For recent/current-state questions, full-store timestamp recency multiplied by one for update-marked bodies, otherwise one-half. |

Form-channel IDF is `1 + ln((N+1)/(df+1))`, separately for body and tags. Surface rare-term IDF uses the union of body/tag surface terms per note. Coverage denominators include unseen query terms with weight one and use one for an empty sum; an unseen exact surface term contributes zero to the rare-term numerator. BM25 uses `ln(1+(N-df+0.5)/(df+0.5))` IDF. Surface tokens use lowercase ASCII alphanumeric runs; lexical query terms additionally follow the shared stopword/comparison rules. Zero-based dated-note ranks are sorted by timestamp and note ID, divided by `max(1,n_dated-1)`; undated notes get 0.5.

`body_overlap`, `tag_overlap`, `source_priority`, `channel_agreement`, `recency`, and `query_recency` have zero selected weight. Extra answer-bearing/temporal-support terms and duplicate/aspect/session-repeat penalties are zero. This does not disable the active date and supersession features. Cue sets, capitalization rules, and morphological exceptions are versioned in the canonical code; the paper appendix provides the operational formulas and status/current/update cues.

## Semantic representation

The selected combined string is `Tags: <sorted paths>`, a newline, then `Note: <body>`. Tags are un-faceted full paths joined with ` | `. If either field is empty, `document_text()` returns the available field without those labels. The original question has no added prefix. The selected field is combined alone, not a weighted average of separately embedded tag and body fields.

The encoder is `sentence-transformers/all-MiniLM-L6-v2`, snapshot `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, with normalized embeddings and a 256-wordpiece input window. Tags and body share this prefix window. Document vectors can be indexed before questions; the multi-field runner encodes each query once across its fields. Full-body chunkmax is a separately named baseline. The historical constructor loads by model name; the exact local snapshot and pinned file hashes are therefore part of a frozen replay, rather than an assertion that its constructor pins `revision=`.

## Whole-body packing and reader input

The QA helper `_pack_notes()` scans rank order, strips the generated first-line header through `render_note_body()`, and tokenizes each complete remaining body with `o200k_base` and `disallowed_special=()`. Empty bodies and bodies exceeding the remaining allowance are skipped; later notes can still fit. The accepted-note cap counts admitted notes rather than examined ranks. No partial note is credited or sent.

| Contract | Body-token allowance | Accepted-note cap |
| --- | ---: | ---: |
| Matched follow-up retrieval curves | 2,048 / 4,096 / 8,192 | None |
| Native QA reference | 16,384 | 12 |

Limits are question-type agnostic. Actual lengths vary with note lengths. Every saved native context is exactly the first 12 ranking IDs (325 Qwen / 318 Gemma); the safety ceiling does not alter those particular memberships. Exact source-body token recounts give means of **5,908.2 Qwen** and **5,913.399371069182 Gemma**. These are body tokens; prompt JSON/instructions/date/session fields, questions, and output tokens are separate costs.

The LongMemEval prompt renders JSON records with retrieval rank, recorded date, source session, and source-body content, sorted by recorded-date string then retrieval rank. Dates prefer note metadata, fall back to filename prefix, then `unknown`. Source sessions prefer metadata's session ID, then source ID. The question date is included. The chain-of-note instruction requests relevant information, date-aware reasoning, a `Final answer:` line, and abstention where needed.

Reader: `gpt-4.1-mini`, temperature 0, output allowance 800. Judge: `gpt-4o-2024-08-06`, temperature 0, output allowance 10. Saved requests/results are the reference; hosted identifiers alone do not guarantee identical serving checkpoints or repeated outputs.

## Keep historical token metrics distinct

The original frozen ranker CSV's legacy token-budget columns clip the boundary note to fill the remaining token allowance, stop, and use answer-span visibility where applicable. **They are not the matched whole-body retrieval metrics.** The matched comparison scripts recompute whole-body skip-and-continue packing over the same ordering. The original QA helper already packs whole bodies. Changing the description does not change those saved outputs.

The exact contract here covers the frozen S-cleaned reference. Historical and other-benchmark results retain their profiles; in particular, historical Qwen ATANT uses a 40% session prior/full-case normalization. Upstream selection exposure remains relevant; score functions do not use gold evidence, but this does not establish untouched end-to-end selection.

## Canonical sources and checks

Read these files on the frozen branch; the mutable development files may differ:

- [ranking_signals.py](../src/methods/tag_graph/retrieval/ranking_signals.py): raw feature definitions, candidate-supplied score mappings, max normalization.
- [ranking.py](../src/evaluations/tag_graph/retrieval/experiments/ranking.py): resolved conditions/default weights, candidate interface, fusion, legacy budget columns.
- [ranking_features.py](../src/evaluations/tag_graph/retrieval/experiments/ranking_features.py): deterministic group shares and body/tag document construction.
- [neural_ranking.py](../src/methods/tag_graph/retrieval/neural_ranking.py): text rendering, cosine fields, min–max normalization.
- [note_ranking.py](../src/methods/tag_graph/retrieval/note_ranking.py): candidate-only session support and stable ranking.
- [answer_ranked.py](../src/evaluations/tag_graph/retrieval/experiments/answer_ranked.py): native QA packing and saved settings.
- [answer_generation.py](../src/evaluations/evaluation/answer_generation.py): header removal, dated JSON and reader prompt.

The paper main section defines the groups, normalization, fusion and session equations, ranking ties, and two packing contracts. `content/appendix/ranking_packing_details.tex` supplies exact operational details. Offline helper checks and source/cached-request inspection verify all 643 saved contexts and 7,716 pinned note bodies, including exact token counts and chronological request contents. They do not regenerate embeddings, rankings, or QA. The development checkout retains these checks under `artifacts/paper_drafts/ranking_packing_revision/`; source and saved-artifact verification remain available in the frozen profile's verifier.
