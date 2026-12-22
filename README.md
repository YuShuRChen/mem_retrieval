# Memory Retrieval

**ARR October 2026 frozen paper reference:** this is the `submission/arr-oct-2026`
release for *TAGGRAPH v2: Hierarchical 5W Filtering for Auditable Agent Memory Retrieval*.
Start with [the frozen profile and verification instructions](reproducibility/taggraph_frozen_qa/README.md).
It preserves the Qwen 325 / provisional Gemma 318 S-cleaned native QA reference.
The full paper also reports matched controls and separately identified historical
studies; this native profile does not claim to package every supporting result.

The matching [Hugging Face revision](https://huggingface.co/datasets/TGMR/four_pass_ingestion/tree/submission%2Farr-oct-2026)
provides the original corpus Git snapshot as a downloadable bundle. The restored `relation_hierarchy_v1/` prefix
is intentional; the general current-`main` commands below are historical setup
instructions and are not the frozen run contract. Use the release instructions
linked above for this paper.

Research framework for graph-based long-term-memory ingestion, retrieval, and
benchmark evaluation.

## Setup

Python 3.10 or newer is required. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

The editable installation makes the `src` and `tools` packages importable
without setting `PYTHONPATH`, including when commands are launched from
another directory.

Generated and pre-extracted benchmark data lives in a separate Hugging Face
dataset repository nested beneath the ignored `data/` directory. Clone it
after cloning this source repository:

```bash
git lfs install
mkdir -p data
git clone \
  https://huggingface.co/datasets/TGMR/four_pass_ingestion \
  data/four_pass_ingestion
```

Install Git LFS first if the `git lfs` command is unavailable.

The resulting `data/four_pass_ingestion/.git` belongs to the dataset
repository; the outer source repository continues to ignore all of `data/`.
Ingestion output paths should therefore begin with
`data/four_pass_ingestion/<benchmark>/...`, not directly with
`data/<benchmark>/...`.

Pull and commit dataset changes from the nested checkout itself:

```bash
git -C data/four_pass_ingestion pull --ff-only
git -C data/four_pass_ingestion status
```

## Commands

```bash
pytest -q
memory-backend --help
memory-ingest --help
memory-evaluate --help
```

Equivalent module commands remain supported:

```bash
python -m src.main
python -m src.commands.ingest_benchmark --help
python -m src.evaluations.evaluate_benchmark --help
```

Use module execution or the installed console commands for package entry
points. Direct file execution such as `python src/main.py` is not a supported
invocation because it does not establish the repository root as an import
location.

See [the evaluation guide](src/evaluations/README.md) for benchmark commands.
Reviewers reproducing the TagGraph retrieval experiments should start with
[the retrieval reproduction guide](REPRODUCIBILITY.md), which pins the source
data, ingested corpus, model revision, completion rule, and experiment commands.
Completed retrieval and answering runs are published separately from ingestion
artifacts; see [evaluation result publication](docs/evaluation_results_publication.md).
