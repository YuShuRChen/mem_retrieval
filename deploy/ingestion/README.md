# Portable ingestion runner

This directory contains the environment-independent deployment layer for
four-pass ingestion. The benchmark adapters and ingestion algorithm live under
`src/`; these files provide matrix expansion, safe resume, progress reporting,
checkpoint publication, and process supervision.

The same launcher can run on a workstation, a general server, or inside a
container. Platform wrappers should set paths and credentials, then call the
shared launcher instead of copying the ingestion runtime.

## Quick start

From the repository root:

```bash
bash deploy/ingestion/launch.sh \
  --config deploy/ingestion/run-config.yaml \
  --validate-only
```

The checked-in configuration is an example matrix. Review its selected
benchmarks, model names, source revisions, limits, and concurrency before an
actual run. Validation performs no dependency installation, network request,
or dataset mutation.

To run with an already provisioned Python environment:

```bash
bash deploy/ingestion/launch.sh \
  --config deploy/ingestion/run-config.yaml \
  --skip-install
```

For a detached workstation process:

```bash
python -m deploy.ingestion.local_process start \
  --config deploy/ingestion/run-config.yaml \
  --skip-install

python -m deploy.ingestion.local_process status
python -m deploy.ingestion.local_process stop
```

The local controller records process identity and logs under
`data/ingestion-state`. On macOS it uses `caffeinate` when available.

## Credentials and endpoints

The launcher loads `.env` when that file exists. Use `--env-file PATH` to
select another operator-owned file. Credential values must never be committed.

Each provider declares numbered key slots in the YAML. Slot 1 accepts either
the numbered name or the conventional unnumbered name, with the numbered value
taking precedence:

```text
OPENAI_API_KEY_1=...
# or, for slot 1 only:
OPENAI_API_KEY=...
```

Google uses `GEMINI_API_KEY`; other providers use
`<PROVIDER>_API_KEY`. An OpenAI-compatible endpoint can be selected with
`API_URL`. Historical Nautilus-compatible runs may use the separate
`NAUTILUS_API_KEY` namespace when that endpoint is selected, which prevents an
OpenAI key from being sent to the wrong service.

A durable Hugging Face publication additionally requires:

```text
HF_TOKEN=...
HF_DATASET_REPO=owner/dataset
```

## State and publication

Portable defaults keep mutable state under ignored local paths:

- dataset checkout: `data/four_pass_ingestion`
- supervisor status and logs: `data/ingestion-state/runs`
- dirty-path journal and repository lock: `data/ingestion-state`

Override these with `DATA_REPO_ROOT`, `INGESTION_RUNS_ROOT`,
`DATA_REPO_DIRTY_ROOT`, and `DATA_REPO_LOCK_FILE`. The publication lifecycle is
serialized and checkpointed through `repository-sync.sh` and
`publish_snapshot.py`.

Useful preparation modes:

```bash
# Validate configuration only.
bash deploy/ingestion/launch.sh --config CONFIG.yaml --validate-only

# Prepare dependencies, benchmarks, and the data checkout, but do not ingest.
bash deploy/ingestion/launch.sh --config CONFIG.yaml --prepare-only

# Reuse a pre-restored data checkout.
bash deploy/ingestion/launch.sh \
  --config CONFIG.yaml \
  --skip-repository-sync
```

Skipping repository preparation does not disable periodic or final
checkpoints. It is intended only for a checkout that was restored and audited
separately.

## Recovery guarantees

Recovery behavior is part of the shared runtime rather than a benchmark- or
case-specific launch file:

- completed cases are reused only after source and sidecar validation;
- a resumable partial case must be a fully audited contiguous prefix;
- an unsafe partial case is archived as a whole before a clean replay;
- provider failures use bounded, observable retries;
- checkpoint publication is atomic and serialized;
- targeted resets are recoverable archives, never silent deletion.

The repository deliberately does not include exact-case replay configurations
or historical cluster jobs. Those are operational records, not requirements
for reproducing the method.

## Kubernetes example

[`kubernetes-job.example.yaml`](kubernetes-job.example.yaml) is the only
checked-in Kubernetes manifest. It is provider-neutral and contains explicit
placeholders for the source revision, Secret, and persistent-volume claim.

Before applying it:

1. Pin `SOURCE_REVISION` to an immutable commit or tag.
2. Set `SOURCE_REPOSITORY` and `HF_DATASET_REPO`.
3. Create the referenced Secret outside the repository.
4. Point the volume at a durable claim, or intentionally replace it with
   another storage mechanism.
5. Review the example run configuration and resource limits.

The Job invokes `deploy/ingestion/launch.sh`; it does not contain a second copy
of ingestion or recovery logic.

## File responsibilities

| File | Responsibility |
| --- | --- |
| `launch.sh` | Common bootstrap and environment setup |
| `run_matrix.py` | Validate and supervise benchmark/model tasks |
| `run_ingestion.py` | Execute one resolved ingestion task |
| `prepare_benchmarks.py` | Fetch pinned benchmark inputs |
| `progress_state.py` | Atomically persist machine-readable progress |
| `repository-sync.sh` | Serialize durable dataset checkout operations |
| `publish_snapshot.py` | Publish and restore primary and auxiliary artifacts |
| `local_process.py` | Start, inspect, and stop a detached local run |
| `run-config.yaml` | Reviewable example matrix |
| `kubernetes-job.example.yaml` | Sanitized Kubernetes Job template |
