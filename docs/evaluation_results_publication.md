# Evaluation result publication

The Hugging Face dataset repository `TGMR/four_pass_ingestion` uses three
independent branches:

| Branch | Contents |
| --- | --- |
| `main` | Published four-pass note corpora and ingestion manifests |
| `artifacts` | Ingestion diagnostics and retained ingestion artifacts |
| `evaluation-results` | Retrieval results, answer-model responses, judge outputs, and summaries |

Evaluation outputs are first written locally beneath
`artifacts/evaluation_results/`. The `data/` tree remains reserved for input
benchmarks, published notes, and model caches.

## Git tracking policy

`artifacts/evaluation_results/` is ignored by default. Full generated outputs
belong on the Hugging Face `evaluation-results` branch, not in normal Git
history. In particular, do not force-add reader responses, per-query rankings,
candidate matrices, raw retrieval exports, or other reproducible intermediate
files.

Paper-facing interpretation and final tables live beside their runners under
`src/evaluations/tag_graph/retrieval/experiments/`. Git may retain a compact
historical result only when it is useful without the full generated bundle:

- Markdown reports and verification notes;
- small SVG figures;
- `run.json`, `selected.json`, and aggregate `summary.json` manifests; and
- compact aggregate or selection CSVs such as `summary.csv` and
  `development_selection.csv`.

This boundary keeps reviewer guidance and selected configurations in the code
repository while the publication manifest preserves the complete evidence and
its exact code/corpus revisions on Hugging Face.

## Initialize the remote branch

This is idempotent:

```bash
python tools/publish_evaluation_results.py --init-only
```

The branch starts from an independent root commit, so it does not display the
corpus or ingestion-artifact trees.

## Publish a completed run

Every source directory must contain `run.json`. Final paper results must be
published from a clean source-code checkout:

```bash
python tools/publish_evaluation_results.py \
  --source artifacts/evaluation_results/relation_hierarchy_v1/experiments/ranking \
  --destination relation_hierarchy_v1/experiments/05_ranking/qwen3-small/all/<run-id>
```

Use a new destination for every changed configuration or rerun. Replacement is
disabled by default so a cited run cannot be silently altered.

The publisher rejects environment files, private-key files, credential-like
text, symlinks, cache files, and individual files larger than 50 MiB. It adds
`publication.json` to each run and updates the branch-level
`evaluation-index.json`.

Each publication manifest records:

- the exact `main` corpus commit;
- the source-code commit and whether the checkout was dirty;
- a SHA-256 digest and inventory of the result bundle; and
- the immutable destination and publication time.

For a diagnostic run made before code is committed, `--allow-dirty-code` is
available. Do not use that option for results cited in the paper.

## Suggested layout

```text
relation_hierarchy_v1/
  experiments/
    01_source_coverage/<ingestion-model>/<benchmark>/<run-id>/
    02_query_to_tag_matching/<ingestion-model>/<benchmark>/<run-id>/
    03_tag_text_fusion/<ingestion-model>/<benchmark>/<run-id>/
    04_hierarchy_expansion/<ingestion-model>/<benchmark>/<run-id>/
    05_ranking/<ingestion-model>/<benchmark>/<run-id>/
```

Downstream answering records belong with the ranking configuration that
produced their context. Store reader responses, judge responses, per-query
metrics, and aggregate summaries together in that Experiment 5 run.
