#!/usr/bin/env bash

set -euo pipefail

CONFIG_PATH="${RUN_CONFIG_PATH:-deploy/nautilus/ingestion/run-config.yaml}"

log() {
  printf '%s [BOOTSTRAP] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"
}

source deploy/nautilus/ingestion/repository-sync.sh

if [ -z "${HF_TOKEN:-}" ]; then
  log "HF_TOKEN is required for durable checkpoints."
  exit 1
fi
if [ ! -f "${CONFIG_PATH}" ]; then
  log "Run configuration does not exist: ${CONFIG_PATH}"
  exit 1
fi

log "Installing the repository, YAML parser, and Hugging Face client."
python -m pip install --quiet --upgrade pip
python -m pip install --quiet -e .
python -m pip install --quiet "PyYAML>=6,<7" --upgrade "huggingface_hub[hf_xet]"
hf auth whoami >/dev/null

log "Preparing selected benchmark checkouts."
python deploy/nautilus/ingestion/prepare_benchmarks.py \
  --config "${CONFIG_PATH}"

log "Preparing the persistent Hugging Face dataset checkout."
prepare_data_repository

log "Validating ${CONFIG_PATH}."
python deploy/nautilus/ingestion/run_matrix.py \
  --config "${CONFIG_PATH}" \
  --validate-only

log "Starting the Python ingestion matrix supervisor."
exec python deploy/nautilus/ingestion/run_matrix.py --config "${CONFIG_PATH}"
