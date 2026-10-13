# TagGraph retrieval reproduction guide

This guide reproduces the implemented retrieval experiments independently for
the Qwen3-small and Gemma `main` ingestion corpora published at the root of
the `four_pass_ingestion` dataset. It is written for a reviewer
starting from a clean clone.

## 1. Check out the checkpoint

Use the head of `codex/relation-hierarchy-pilot` while the gated paper reruns
are in progress. The final paper artifact will replace this moving branch
reference with an immutable tag after Experiments 1–6 and their reports are
frozen.

```bash
git fetch origin codex/relation-hierarchy-pilot
git checkout codex/relation-hierarchy-pilot
```

Python 3.10 or newer and `uv` are required. Install the project, test tools,
and local semantic ranker dependencies:

```bash
uv sync --extra semantic-ranking
```

No answer-model API key is needed for Experiments 1–6. The semantic ranking
experiments use a local CPU model.

## 2. Download and verify frozen inputs

```bash
.venv/bin/python tools/prepare_retrieval_paper_data.py --download-all
```

This downloads only the four benchmark inputs, eight corpus subtrees (four
for each ingestion model), and the selected embedding model. It then checks source hashes,
corpus content hashes, file and byte counts, the embedding-model revision, and
the exact set of complete LongMemEval-S-cleaned cases. Re-run without a
download flag for a read-only preflight check:

```bash
.venv/bin/python tools/prepare_retrieval_paper_data.py
```

All immutable revisions and hashes are recorded in
`reproducibility/taggraph_retrieval_v1.json`. The key pins are:

| Input | Revision |
| --- | --- |
| ATANT | `7cff6ae1a0d6447365fa60c366dc04304ec0455c` |
| LoCoMo | `3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376` |
| LongMemEval cleaned data | `98d7416c24c778c2fee6e6f3006e7a073259d48f` |
| Four-pass corpus | `3ca28d606987b24731b43e5e8c1e06102d9f559a` |
| MiniLM ranker | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` |

Expect roughly 780 MB of selected corpus files plus about 175 MB for the
MiniLM snapshot. Hugging Face may use additional cache space while downloading.

## 3. Run the fast reviewer check

The smoke run executes one case and a few queries from every benchmark through
each implemented experiment for both ingestion models:

```bash
.venv/bin/python tools/run_retrieval_paper_experiments.py \
  --smoke \
  --output-root artifacts/evaluation_results/reviewer_smoke
```

This checks that Experiments 1–6 load the frozen data, construct their
candidates and scores, and write the documented result files. It is a
functional check and is not expected to reproduce the paper percentages.

## 4. Reproduce the full tables

```bash
.venv/bin/python tools/run_retrieval_paper_experiments.py \
  --experiments 1 2 3 4 5 6 \
  --output-root artifacts/evaluation_results/reviewer_full
```

Experiments run sequentially, and each experiment completes both ingestion
models before the next experiment starts. Results are written under
`<output-root>/qwen3-small/<experiment>/` and
`<output-root>/gemma/<experiment>/`. The full
CPU run is long because Experiment 5 sweeps 93 ranking configurations and Experiment 6 evaluates graph-ranking methods against the selected baseline. The command prints each
underlying module invocation before it starts, so a stopped run can be resumed
by requesting the remaining experiment numbers with the same output root.

The experimental protocol through Experiment 6 is frozen. Experiment 1 has a
final two-model result. Final numbers for Experiments 2–6 are pending the gated
reruns; their checked-in Qwen-only values are historical preliminary results
and must not be copied into the paper as final tables.

Experiment 6 graph-ranking fusion is included because it directly tests the
paper's graph claim. Experiment 7 filter-ranking/context-packing interaction
remains follow-up work and is not part of this paper's reviewer command.

Use `--dry-run` to inspect commands and `--list` to list implemented runners.
Add repeated `--benchmark` options for a benchmark-specific diagnostic run.

## 5. What should be counted

The evaluation uses all complete cases and excludes incomplete ingestion
directories before assigning development and evaluation splits.

| Benchmark | Evaluation population |
| --- | ---: |
| ATANT | 1,835 queries across core and four stress splits |
| LoCoMo | 1,986 queries; 1,979 have evaluable exact-note labels |
| LongMemEval oracle | 500 complete cases |
| LongMemEval S-cleaned, Qwen3-small | 490 complete cases out of 500 |
| LongMemEval S-cleaned, Gemma | 423 complete cases out of 500 |

The partial S-cleaned case directories and included case IDs for both models
are listed in the machine-readable specification. Percentages use 490 for
Qwen3-small and 423 for Gemma. Incomplete cases are excluded before split
assignment and aggregation.

All LongMemEval case manifests in the pinned `main` corpus record
`role_aware_messages_v2`. This adapter retains nonempty messages according to
their recorded roles, including assistant-first, repeated-role, and trailing
messages. The positional-pairing caveat for historical `reserved_slots_v1`
corpora does not apply to these results.

The checked-in Qwen-only Experiment 5 checkpoint selected
`combined_neural50_hybrid_50`. Across all 490 completed S-cleaned cases it
reports note MRR@20 `0.9439`, note Hit@5 `97.35%`, and exact-source hit within
2,048 proxy tokens `95.71%`. These measure retrieval of annotated evidence;
they are not downstream answer accuracy. These are historical preliminary
values; the final paper tables must come from the independent two-model rerun.

## 6. Inspect results

Each experiment writes its report and tabular evidence under the requested
output root. The common files are:

- `summary.csv`: aggregate results by benchmark and condition;
- `per_query.csv`: query-level ranks, coverage, and diagnostics when emitted;
- `run.json`: arguments, revisions, hashes, and run identity;
- `summary.md`: generated human-readable table; and
- selection and paired-change CSV files for experiments that tune a condition.

The purpose, method, exact standalone command, and interpretation for each
experiment live beside its runner in
`src/evaluations/tag_graph/retrieval/experiments/`. The experiment catalog is
`src/evaluations/tag_graph/retrieval/EXPERIMENTS.md`.

The checked-in Experiment 5 `run.json` records execution at base commit
`9575c35`; the result and its compact verification artifacts were reviewed and
published in commit `31a3787`. The selected condition and aggregate quality
metrics for the three earlier benchmarks were unchanged in that publication.
The final paper rerun should record the final tagged source revision directly.

## 7. Run the reproducibility tests

```bash
.venv/bin/pytest -q tests/tools/test_retrieval_paper_reproducibility.py
```

These tests cover the corpus digest contract and the commands assembled by the
reviewer runner. They do not replace the data preflight or full experiment run.
