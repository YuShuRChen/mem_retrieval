# Frozen TagGraph candidate filtering and recovery

This is the maintained admission contract for the frozen LongMemEval-S-cleaned Qwen 325 / provisional Gemma 318 reference. It is checked against the canonical implementation on `codex/taggraph-frozen-qa` and the saved native candidate exports. It defines admission before ranking; it is not a new method or result. The profile and offline verifier live under `reproducibility/taggraph_frozen_qa/` on that branch.

## Inputs and channel definitions

The input is an original question and a fixed store of individual Markdown notes. [Header memberships](taggraph_structured_index.md) retain facets and paths; body features exclude the generated header. Historical `SessionFeatures`/`session_ids` names hold note IDs here, not whole source sessions.

| Symbol | Definition |
| --- | --- |
| L | Notes reached through WordNet-expanded lexical tag matching. |
| D | Notes with an attached tag path whose maximum independent-component cosine reaches the model's threshold. |
| B | Notes with at least one original-question term matching normalized body forms; an empty filtered question returns all notes as a guard. |
| F | Notes with a non-placeholder tag in any five-W facet inferred from explicit question wording. |
| G | F if both L and B are empty; otherwise empty. |
| A | L union D union G. |

The gate does not test whether A, D, or L union D is empty. A nonempty dense-only pool can receive F. A nonempty B can block F even though B is not automatically admitted.

## Frozen model-specific settings

| Setting | Qwen | Provisional Gemma |
| --- | --- | --- |
| Dense tag representation | Independent-level maximum | Same |
| Dense cosine threshold | 0.15, inclusive | 0.10, inclusive |
| Lexical tag source | WordNet specificity | Same |
| Body overlap minimum | One normalized original query term | Same |
| Facet gate | L empty AND B empty | Same |
| Extra body recovery | Up to 96 positive-cosine notes in B outside A | None |
| Final candidate membership | A union recovered fringe | A |

Qwen's 96 limit is on additions, not on total candidates. Recovery is not a global dense top-96 search and does not union every body-overlap note. Final ranking subsequently uses source-session information; source-session admission is not this frozen note-level rule.

## Lexical tag matching

Canonical sources: [tag_matching.py](../src/methods/tag_graph/retrieval/tag_matching.py), [tag_candidates.py](../src/methods/tag_graph/retrieval/tag_candidates.py), [token_comparison.py](../src/methods/tag_graph/token_comparison.py).

- The initial filter lowercases, extracts ASCII alphanumeric runs, removes the fixed stopword set, and drops single-character nondigits.
- Comparison forms keep original tokens and add conservative plurals, progressive forms, and the declared relax/forest/make families. Generic derived query-root forms are removed while the original query token is retained.
- `wordnet_synonyms()` examines the first three synsets per filtered token, excludes multiword/hyphenated and one-character aliases, removes the original token, sorts aliases, and keeps at most eight per token. The alias union is appended to the original question.
- `wordnet_specificity` scores matching prefix nodes using matched-term IDF, depth, descendant-note count, and facet agreement. Ordering prioritizes matched-term count, score, fewer reached notes, depth, then node ID. Qwen uses a 100,000-tag safety limit; Gemma allows its node count. The frozen evaluated cases admit all matching tags rather than a small top-k set.
- Prefix matches contribute their descendant note memberships. No additional ontology-edge traversal stage is activated.

WordNet is a runtime resource required for fresh lexical generation. The saved channel exports identify exact reference memberships; the code/profile alone does not attest a separately installed WordNet corpus's bytes.

## Dense tag matching and body overlap

Canonical sources: [dense_tag_matching.py](../src/methods/tag_graph/retrieval/dense_tag_matching.py), [compact_filtering.py](../src/methods/tag_graph/retrieval/compact_filtering.py), [filtering.py](../src/methods/tag_graph/retrieval/filtering.py).

Both conditions use the pinned `sentence-transformers/all-MiniLM-L6-v2` snapshot `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. A component is rendered with its facet, such as `what: hiking`, replacing underscores with spaces. The maximum question/component cosine scores an attached path; every note exactly carrying a threshold-passing path is admitted. Dense matching uses the original question, not its WordNet expansion.

B is a separate lexical body-overlap channel using the original question and morphological comparison forms. It is not a dense-body baseline, BM25 ranking, or an unconditional body union. Its empty-query guard returns all notes rather than silently discarding the store.

## Facet inference

`infer_query_facets()` reads explicit alphabetic words:

- Who, When, Where, and Why select their corresponding facets.
- What or Which selects What.
- The first How selects When when the next word is Long or Often; otherwise it selects What.
- Multiple cues can select multiple facets. No recognized cue yields no facet pool.

`facet_candidate_ids()` returns notes bearing any requested non-placeholder facet. Extra is not a fallback facet. The specificity score's historical facet bonus is separate and treats How as What; do not substitute that helper for recovery inference.

## Qwen fringe recovery and score boundaries

`body_fringe_recovery_candidates()` considers only B minus A. The original question and source bodies are embedded with the historical 256-wordpiece prefix window, without generated tag headers. `top_positive_ids()` sorts by descending cosine and lexicographic note ID for ties, then returns up to 96 strictly positive entries. Zero/negative scores do not enter. Gemma bypasses this extra stage rather than calling the positive-top-k helper with an invalid zero limit.

Full-body chunkmax, all-body union, global dense top-k, always-on facets, hard tiers, and the later soft-tier prior are separately named controls. They must not replace this native reference by changing a caption.

## Saved-export interface

The canonical runner/loader sources are [filter_recovery_audit.py](../src/evaluations/tag_graph/retrieval/experiments/filter_recovery_audit.py), [filter_compactness_sweep.py](../src/evaluations/tag_graph/retrieval/experiments/filter_compactness_sweep.py), [tag_text_fusion.py](../src/evaluations/tag_graph/retrieval/experiments/tag_text_fusion.py), and [ranking.py](../src/evaluations/tag_graph/retrieval/experiments/ranking.py).

- Qwen ranking loads policy `standard` from its saved recovery-audit `candidate_sets.csv`.
- Gemma ranking loads `tags_gated_facet` from its saved `channel_candidates.csv`. That loader unions the exported lexical/dense channels, then adds facets only when lexical and body-overlap-1 channels are empty. The upstream manifest's dense-selected Experiment 3 label is not the final ranking membership contract.
- Both loaders check model identity. Candidate ID sets are matched against the complete saved native ranking IDs for all 325/318 reference questions.
- The filter supplies unordered membership to the [frozen ranker and context packer](taggraph_ranking_and_packing.md). The frozen ranker uses neutral admission provenance and zero source-priority/channel-agreement weights. Hard tier sorting and later soft-tier ranking are separate experiments.

The membership controls retain the declared ranker features; “body-only admission” therefore does not remove every tag-derived ranking signal. Gold labels are used for evaluation and historical selection, not as inputs to these per-question admission rules. Earlier selection exposure remains part of the evaluation qualification.

## Paper placement and verification

The main Method section defines L/D/B/F, the exact gate, base/recovered sets, and the key Qwen/Gemma settings. The appendix supplies normalization, expansion limits, cue inference, ties, score boundaries, and export details. This contract is specifically the frozen S-cleaned reference; other benchmark and historical controls retain their own run profiles.

Verification uses the actual frozen helpers on synthetic inputs and the actual canonical loaders on saved reference exports. It checks the dense-nonempty gate case, blocked fallback, nonpositive exclusions, the additional-note limit, lexicographic ties, empty-token behavior, and all 643 saved candidate memberships. It runs no learned encoder, new QA, or benchmark comparison.
