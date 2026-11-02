# Portable ingestion runner

This directory contains the environment-independent ingestion deployment. It
is the single code path used by a workstation, a general-purpose server, and
the Nautilus Kubernetes wrapper. The benchmark adapters and four-pass
ingestion implementation remain under `src/`; this directory supplies the
matrix supervisor, progress/checkpoint handling, pinned benchmark preparation,
and Hugging Face publication lifecycle.

## Run on a server or workstation

From the repository root:

```bash
bash deploy/ingestion/launch.sh \
  --config deploy/ingestion/run-config.yaml
```

For a long-running job on a workstation, start it detached so closing the
terminal or ending a Codex turn cannot orphan the matrix workers:

```bash
python -m deploy.ingestion.local_process start \
  --config deploy/ingestion/run-config.yaml \
  --skip-install

python -m deploy.ingestion.local_process status
python -m deploy.ingestion.local_process stop
```

The controller records PID identity and a persistent log under
`data/ingestion-state`; on macOS it also uses `caffeinate` to prevent sleep.

The launcher loads `.env` when it exists. Use `--env-file PATH` to select a
different file. At minimum, a durable run needs:

```text
HF_TOKEN=...
API_URL=https://ellm.nrp-nautilus.io/v1
NAUTILUS_API_KEY_1=...
```

The endpoint selects the credential namespace: Nautilus uses numbered
`NAUTILUS_API_KEY` variables while the official OpenAI endpoint uses numbered
`OPENAI_API_KEY` variables. The selected YAML determines which numbered
credential slots are required. A
configuration that references slots 1 through 6 still requires all six
variables. For a single credential, set the provider and each selected model's
`api_key_slots` to `[1]`; normally also set `max_parallel_runs: 1` so multiple
model-specific limiters do not compete for one account quota. This changes
only scheduling and credentials, not the ingestion prompts or algorithms.

Portable defaults keep runtime state under ignored local paths:

- dataset checkout: `data/four_pass_ingestion`
- supervisor status and logs: `data/ingestion-state/runs`
- dirty journal and repository lock: `data/ingestion-state`

Override these with `DATA_REPO_ROOT`, `INGESTION_RUNS_ROOT`,
`DATA_REPO_DIRTY_ROOT`, and `DATA_REPO_LOCK_FILE`. Existing Nautilus settings
continue to point them at `/state` on its PVC.

Useful commands:

```bash
# Configuration-only check; no installs, clones, or API calls.
bash deploy/ingestion/launch.sh --config CONFIG.yaml --validate-only

# Reuse an already provisioned Python environment.
bash deploy/ingestion/launch.sh --config CONFIG.yaml --skip-install

# Prepare dependencies, pinned benchmarks, and the data checkout without run.
bash deploy/ingestion/launch.sh --config CONFIG.yaml --prepare-only
```

Normally retain repository preparation so the launcher validates and restores
the Hugging Face publication before starting. `--skip-repository-sync` is also
valid for an explicitly pre-restored continuation worktree; it skips only the
startup preparation. Periodic and final checkpoints still use the shared
Hugging Face publication code during the matrix run.

## Platform adapters

Nautilus-specific Kubernetes manifests, secrets, PVCs, and operational notes
live in `deploy/ingestion/nautilus`. Its entrypoint is deliberately a thin
wrapper around `deploy/ingestion/launch.sh`. Other platforms should likewise
set environment paths/credentials and call the shared launcher rather than
forking the ingestion runtime.
