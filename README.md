# Memory Retrieval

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
python -m src.evaluations.ingest_benchmark --help
python -m src.evaluations.evaluate_benchmark --help
```

Use module execution or the installed console commands for package entry
points. Direct file execution such as `python src/main.py` is not a supported
invocation because it does not establish the repository root as an import
location.

See [the evaluation guide](src/evaluations/README.md) for benchmark commands
and [the refactor handoff](docs/refactor_handoff.md) for the full architecture
and compatibility contracts.
