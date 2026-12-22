# ARR October 2026 frozen TagGraph reference

Branch `submission/arr-oct-2026` preserves the native LongMemEval-S-cleaned retrieval configuration behind **Qwen 275/325 (84.62%)** and **provisional Gemma 267/318 (83.96%)**. It starts at source commit `a6f962c42ba948fb3ebc7f992e81fcb8e6359638`, whose ranker files match both archived implementations and whose two filter runners match their saved execution hashes. Algorithm files are unchanged from that base.

`profile.json` pins source hashes, the benchmark, all 325/318 question identities, model-specific corpus case trees, configuration, model files, and external saved artifacts. `verify.py` is an offline verification tool, not a second retrieval implementation. `verification.json` records the initial full verification.

## Public release and corpus checkout

This release supports *TAGGRAPH v2: Hierarchical 5W Filtering for Auditable Agent Memory Retrieval*.
The source branch is [submission/arr-oct-2026](https://github.com/YuShuRChen/mem_retrieval/tree/submission/arr-oct-2026).
Its algorithm files remain byte-identical to the frozen source base named in
`profile.json`; the release adds documentation without changing that profile.

```sh
git clone --branch submission/arr-oct-2026 --single-branch \
  https://github.com/YuShuRChen/mem_retrieval.git
cd mem_retrieval
mkdir -p data
curl --location --fail \
  'https://huggingface.co/datasets/TGMR/four_pass_ingestion/resolve/submission%2Farr-oct-2026/taggraph-arr-oct-2026-corpus.bundle' \
  --output data/taggraph-arr-oct-2026-corpus.bundle
git clone --branch submission/arr-oct-2026-snapshot \
  data/taggraph-arr-oct-2026-corpus.bundle data/four_pass_ingestion
python3 reproducibility/taggraph_frozen_qa/verify.py \
  --source-only --corpus-repo data/four_pass_ingestion
```

The bundle restores the exact snapshot `03e2b6940044b36fb2ce1b9354ad2b53260b05f1`
cited in the paper, including its original Git objects and case-tree hashes.
Hugging Face requires binary archives in Xet/LFS storage, so its submission
branch distributes the bundle rather than presenting this original SHA as a
browsable Hub revision. Keep the restored `relation_hierarchy_v1/` prefix. This check verifies
354 source/configuration files and all 643 evaluation-case trees; it does not
regenerate embeddings, rankings, or answers. Full saved-reference verification
requires the external artifacts listed below.

## Configuration

| Component | Qwen | Provisional Gemma |
| --- | --- | --- |
| Ingestion condition | Frozen Qwen notes | Frozen provisional Gemma notes |
| Initial candidates | Lexical WordNet tag matches union dense independent-level matches | Same channel union |
| Dense tag threshold | 0.15 | 0.10 |
| Facet addition | When lexical-tag and body-overlap channels are both empty | Same gate |
| Additional body recovery | Up to 96 positive-cosine notes from the body-overlap fringe | None |
| Selected ranker | `lastgold_combined_n50_max30` | Same condition |
| Scoring | Equal deterministic / MiniLM, then 30% max-note session prior | Same weights |
| Native neural text | Tag paths followed by body; 256-wordpiece prefix | Same representation |
| Reader context | Up to 12 complete bodies, at most 16,384 body tokens | Same caps |

There is no active hierarchy traversal, hard tier ordering, or later soft-tier prior in these QA references. Full-store document statistics and candidate-dependent normalization are distinct. Source-priority/channel-agreement and added temporal-support/answer-bearing weights are zero. Date-related deterministic features remain active.

The reader is `gpt-4.1-mini`, the judge is `gpt-4o-2024-08-06`, and temperature is zero; output allowances are 800 and 10 tokens. Saved requests/results are frozen. These hosted-model identifiers do not establish an immutable backend checkpoint or guarantee identical regenerated responses.

## Verify

The verifier requires only Python's standard library. It makes no model downloads, encoding calls, API calls, or pipeline executions. From this checkout:

```sh
python3 reproducibility/taggraph_frozen_qa/verify.py --source-only
```

For full verification, supply an archive/checkout containing the pinned `benchmark/` and `artifacts/evaluation_results/` files, the separate ingestion Git repository, and the local Hugging Face cache:

```sh
python3 reproducibility/taggraph_frozen_qa/verify.py \
  --reference-root /path/to/reference-checkout \
  --corpus-repo /path/to/four_pass_ingestion \
  --model-cache /path/to/huggingface
```

The tool checks:

- All pinned source and lock/configuration files.
- Benchmark and saved QA/ranking/candidate/request-cache file hashes.
- Exact question populations, saved answer counts, and active ranking settings.
- Saved candidate membership, first-12 QA context IDs, and complete-evidence counts.
- The corpus commit/case-tree identities when `--corpus-repo` is supplied.
- Exact cached MiniLM file bytes when `--model-cache` is supplied.

Missing external artifacts fail full verification. Optional corpus/model checks report when skipped; a source-only pass is not a full reproduction. The checker verifies saved token counts/bounds, not independent re-tokenization of every body. It does not regenerate rankings or answer prompts and does not rerun QA.

## Reuse the frozen implementation

The canonical source remains under `src/`. The frozen Qwen candidate runner is `src/evaluations/tag_graph/retrieval/experiments/filter_recovery_audit.py`; its `standard` export feeds ranking with the `standard` policy. Gemma's saved `channel_candidates.csv` feeds `ranking.py` with `tags_gated_facet`. That loader unions lexical and dense channels even though the upstream channel-generation metadata also contains a dense-selected condition. The selected scorer is in `ranking.py`, `ranking_features.py`, `ranking_signals.py`, `neural_ranking.py`, and `note_ranking.py`.

Read saved run JSONs for resolved historical settings. The CLI defaults are not themselves the frozen configuration. Do not execute the QA runner merely to inspect or validate this freeze; new paid inference is a separate operation.

For a fresh local retrieval replay, materialize notes from corpus commit `03e2b6940044b36fb2ce1b9354ad2b53260b05f1`, use the pinned model snapshot and existing runners, and compare output to the saved reference. Do not substitute the ingestion repository's current working directory or the currently resolved model `main`. This branch supplies the pinned reference and canonical source; it does not add a new all-in-one inference launcher.

For the distinction between the reconstructed graph and the executed membership index, see [structured-index construction](../../docs/taggraph_structured_index.md). This includes the sorted topic identifier, Extra-tag graph edges, and direct header membership.

For exact channel definitions, the lexical/body-empty facet gate, and Qwen's positive-cosine fringe boundary, see the [candidate filtering and recovery contract](../../docs/taggraph_candidate_filtering.md). Its canonical loader checks cover all 325/318 saved native candidate memberships.

For the active feature weights, full-store statistics versus candidate normalization, 30% session prior, and whole-body context construction, see the [ranking and packing contract](../../docs/taggraph_ranking_and_packing.md). It also distinguishes legacy clipped-budget ranker columns from matched whole-body comparisons. Offline checks recount the 7,716 selected bodies and match all 643 saved reader requests without regenerating embeddings or QA.

## Scope and provenance

The corpus is published separately on [Hugging Face](https://huggingface.co/datasets/TGMR/four_pass_ingestion/tree/submission%2Farr-oct-2026). The branch packages the unchanged original Git history as a bundle stored through Xet/LFS; its Hub commit is a packaging identity, and the original corpus SHA is restored from the bundle. Benchmark, model-cache, and saved-result files remain external and are identified in `profile.json`; this source/corpus release does not assert that every external file has a public download. No mutable development-corpus symlinks are installed.

The recorded Qwen run HEAD predates some then-uncommitted execution files. This later source base matches the saved runner hashes and archived ranker bytes; the recorded run HEAD alone is insufficient. The corpus also contains resumed ingestion across policy versions. Inspected archived manifests record repair v8 and earlier continuation, while this source reference includes repair v10. Later repair code is not retroactively attributed to the stored notes. Reproduction over saved notes and regeneration of those notes are separate contracts.

The 325/318 questions are frozen ranker-evaluation populations. Earlier upstream selection exposure remains. The full-500 Qwen score, LoCoMo/ATANT configurations, historical experiments, later ranker variants, and paper sources are outside this native QA freeze. In particular, the historical Qwen ATANT 40% prior is not silently replaced by this 30% S-cleaned profile.

## Maintaining the freeze

Treat this branch as the reference. Experimental development belongs on another branch. Record a new profile/version if any result-affecting input changes. Do not update expected hashes merely to silence verification failures. Keep the existing algorithms canonical rather than copying them into manuscript or inspection scripts.
