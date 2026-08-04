# 2026-07-03 submission snapshot — provenance

This branch reconstructs the code state as of the COLM 2026 workshop
submission (2026-07-03). It is a reconstruction, not a checkout: **no commit
exists for 07-02 or 07-03.** The history jumps from `32d0ade` (07-01 10:24)
to `8de327d` (07-17 18:29), and everything in between survived only as
working-tree files and one dangling stash.

Read this before treating any file here as "what we submitted".

## Where each part came from

| Part | Source | Faithful to 07-03? |
|---|---|---|
| Everything not listed below | `32d0ade`, 07-01 10:24 | yes, last commit before submission |
| `src/methods/tag_graph/retrieval.py`, `graph.py` | dangling stash `dce6d54`, 07-01 21:38 | yes |
| `references/evaluations/paired_bootstrap.py` | disk, mtime 07-01 18:03 | yes |
| `references/evaluations/atant_to_taggraph.py` | disk, mtime 07-01 22:33 | yes |
| `references/evaluations/significance_report.py` | disk, mtime 07-02 12:24 | yes |
| Other `references/evaluations/*.py` | disk, mtimes 05-28 to 06-30 | yes, untouched since before the window |
| `references/evaluations/offline_eval.py` | `32d0ade` + restored CLI wiring (`f232d74`) | partly, see below |
| `references/evaluations/atant_offline_eval.py` | disk, mtime 07-27 | **no**, earliest surviving version |
| `references/evaluations/longmemeval_to_taggraph.py` | disk, mtime 07-21 | **no**, earliest surviving version |
| `artifacts/evaluation_results/summaries/summary_comparison*.csv` | `HEAD`, mtime 07-27 | **no**, earliest surviving version |
| `eval/results/paper_lexical/*.csv` | disk, content from the 07-02 runs | yes in content; mtimes reset to 08-01 by the recovery commit `e402127` |
| `eval/results/**/*.log` (55 files) | disk, mtimes 06-30 to 07-02 | yes |

The logs are force-added too (`*.log` is gitignored) and they are load-bearing,
not decoration. See "Numbers that survive only in the logs" below.

`references/` is matched by `.gitignore` and every file under it was dropped
from tracking by the 07-31 hard reset to `origin/main`. The files here are
force-added. Do not "clean up" that ignore rule without re-checking that
`offline_eval.py` stays tracked.

## The one reconstructed file

`offline_eval.py` lost its `--lexical-variant` flag. The switch itself
survived in the 07-01 stash (`retrieve()` implements basic / stopwords /
tfidf, `engine.search()` takes `variant=`), but the CLI end was added on
07-02 and that version of the file exists nowhere: the 07-31 reset deleted
it from disk, and `32d0ade` predates it. Commit `f232d74` rewrites those
three lines. Without it the paper's three lexical variants cannot be run
from the command line.

## Verification

The reconstruction reproduces the paper's lexical numbers exactly. First 25
`longmemeval_s_cleaned` cases, gpt-oss notes, compared row-by-row against
`eval/results/paper_lexical/<variant>_gpt-oss.csv` on recall@1/3/5, MRR, and
the top-1 retrieved filename:

| variant | cases compared | metric mismatches | top-1 file differs |
|---|---|---|---|
| basic | 25 | 0 | 0 |
| stopwords | 25 | 0 | 0 |
| tfidf | 25 | 0 | 0 |

## Reproducing

`data/` and `benchmark/` are gitignored and not on this branch. Point at the
main working copy.

The corpus paths moved on 08-02: extraction runs were sorted into versioned
subdirectories, and the corpus the paper used is now under
`legacy_2026-06_unversioned`. Passing the old flat path silently retrieves
nothing (every case logs "Case directory not found" and the run finishes with
zero rows).

```
python references/evaluations/offline_eval.py \
  --dataset   <repo>/benchmark/longmemeval/longmemeval_s_cleaned.json \
  --preextracted-dir <repo>/data/longmemeval/longmemeval_s_cleaned/tag_graph/openai/gpt-oss/legacy_2026-06_unversioned \
  --retrieval lexical --lexical-variant tfidf \
  --llm dummy --output /tmp/tfidf_gpt-oss.csv
```

Swap `--lexical-variant` for basic / stopwords, and `gpt-oss` for
`qwen3-small` or `gemma`, to fill the rest of the grid. `--llm dummy` keeps
it retrieval-only. Omit `--limit` for the full N=500.

## Numbers that survive only in the logs

The 07-31 hard reset deleted the openclaw JSON reports and the 08-01/08-02
recovery never got them back. Only
`eval/results/openclaw_notes/report_s_cleaned_gpt-oss_n500.json` survives,
because `32d0ade` had committed it. Everything else openclaw produced now
exists only as console output:

- `eval/results/openclaw_atant/run_*.log` — per-category MRR_strict /
  MRR_any / recall@5 / search_p50 tables for ATANT core and stress rounds
  2-5, native plus all three note extractions. This is the openclaw column
  of Table 1. Each log signs off by pointing at a `report_*.json` in the
  same directory; none of those files exist.
- `eval/results/openclaw_notes/run_*.log` — the LongMemEval-S and oracle
  runs, including the `run_dense_pfx_*` pair behind the negative nomic
  prefix result.
- `eval/results/paper_lexical/bm25_runs.log` — the BM25 baseline numbers
  (kept out of the paper by decision, repo record only).
- `eval/results/paper_lexical/depth_sweep.log` — the retrieval-depth sweep.

If a reviewer asks for an openclaw number that no CSV here backs, it comes
from these logs.

## What is not here

- **The 08-04 A-MEM logs** under `eval/results/amem_atant_core/`. That work
  postdates the submission.
- **The paper LaTeX.** `Knowledge_Graph_For_AI_Agents__Long_Term_Memory/`
  stays out of this branch by decision; it is a code artifact branch.
- **The teammate's AdaptiveGraph implementation.** It was never in this repo.
  Table 1-2 numbers for it come from the summary grid CSVs included here.
