#!/usr/bin/env bash

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repository_root="$(cd "${script_dir}/../.." && pwd)"

config_path="${RUN_CONFIG_PATH:-deploy/ingestion/run-config.yaml}"
env_file="${INGESTION_ENV_FILE:-${repository_root}/.env}"
env_file_explicit=false
install_dependencies=true
prepare_benchmarks=true
sync_repository=true
validate_only=false
prepare_only=false

usage() {
  cat <<'EOF'
Usage: deploy/ingestion/launch.sh [options]

Run the same ingestion matrix locally, on a general server, or through a
platform-specific wrapper.

Options:
  --config PATH            Matrix YAML (default: deploy/ingestion/run-config.yaml)
  --env-file PATH          Environment file to load (default: .env when present)
  --skip-install           Do not install/refresh Python dependencies
  --skip-benchmark-prepare Reuse already prepared benchmark checkouts
  --skip-repository-sync   Reuse DATA_REPO_ROOT without fetching from Hugging Face
  --validate-only          Validate the YAML without network or filesystem setup
  --prepare-only           Prepare dependencies, benchmarks, and data, then exit
  -h, --help               Show this help
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --config)
      [ "$#" -ge 2 ] || { printf '%s\n' "--config requires a path" >&2; exit 2; }
      config_path="$2"
      shift 2
      ;;
    --env-file)
      [ "$#" -ge 2 ] || { printf '%s\n' "--env-file requires a path" >&2; exit 2; }
      env_file="$2"
      env_file_explicit=true
      shift 2
      ;;
    --skip-install) install_dependencies=false; shift ;;
    --skip-benchmark-prepare) prepare_benchmarks=false; shift ;;
    --skip-repository-sync) sync_repository=false; shift ;;
    --validate-only) validate_only=true; shift ;;
    --prepare-only) prepare_only=true; shift ;;
    -h|--help) usage; exit 0 ;;
    *) printf 'Unknown option: %s\n' "$1" >&2; usage >&2; exit 2 ;;
  esac
done

log() {
  printf '%s [INGESTION] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"
}

cd "${repository_root}"

if [ -f "${env_file}" ]; then
  log "Loading environment from ${env_file}."
  set -a
  # The environment file is trusted operator input and is never echoed.
  source "${env_file}"
  set +a
elif [ "${env_file_explicit}" = true ]; then
  log "Environment file does not exist: ${env_file}"
  exit 1
fi

if [ -n "${PYTHON:-}" ]; then
  python_command="${PYTHON}"
elif [ -x "${repository_root}/.venv/bin/python" ]; then
  python_command="${repository_root}/.venv/bin/python"
else
  python_command="python3"
fi
state_root="${INGESTION_STATE_ROOT:-${repository_root}/data/ingestion-state}"
export DATA_REPO_ROOT="${DATA_REPO_ROOT:-${repository_root}/data/four_pass_ingestion}"
export INGESTION_RUNS_ROOT="${INGESTION_RUNS_ROOT:-${state_root}/runs}"
export DATA_REPO_DIRTY_ROOT="${DATA_REPO_DIRTY_ROOT:-${state_root}/dirty}"
export DATA_REPO_LOCK_FILE="${DATA_REPO_LOCK_FILE:-${state_root}/repository.lock}"
export DATA_REPO_MIGRATION_MARKER="${DATA_REPO_MIGRATION_MARKER:-${state_root}/repository.migrated}"
export LEGACY_UPLOAD_ROOTS="${LEGACY_UPLOAD_ROOTS:-}"
export MIGRATE_LEGACY_UPLOAD_ROOTS="${MIGRATE_LEGACY_UPLOAD_ROOTS:-false}"
export DATA_REPO_GIT_NAME="${DATA_REPO_GIT_NAME:-Ingestion runner}"
export DATA_REPO_GIT_EMAIL="${DATA_REPO_GIT_EMAIL:-noreply@localhost}"
export HF_DATASET_REPO="${HF_DATASET_REPO:-TGMR/four_pass_ingestion}"
export DATA_REPO_URL="${DATA_REPO_URL:-https://huggingface.co/datasets/${HF_DATASET_REPO}}"
export DATA_REPO_BRANCH="${DATA_REPO_BRANCH:-main}"

if [ ! -f "${config_path}" ]; then
  log "Run configuration does not exist: ${config_path}"
  exit 1
fi

if [ "${validate_only}" = true ]; then
  exec "${python_command}" -m deploy.ingestion.run_matrix \
    --config "${config_path}" --validate-only
fi

if [ "${install_dependencies}" = true ]; then
  log "Installing the repository, YAML parser, and Hugging Face client."
  "${python_command}" -m pip install --quiet --upgrade pip
  "${python_command}" -m pip install --quiet -e .
  "${python_command}" -m pip install --quiet "PyYAML>=6,<7" --upgrade "huggingface_hub[hf_xet]"
fi

if [ "${prepare_benchmarks}" = true ]; then
  log "Preparing selected benchmark checkouts."
  "${python_command}" -m deploy.ingestion.prepare_benchmarks --config "${config_path}"
fi

if [ "${sync_repository}" = true ]; then
  if [ -z "${HF_TOKEN:-}" ]; then
    log "HF_TOKEN is required for durable Hugging Face checkpoints."
    exit 1
  fi
  if command -v hf >/dev/null 2>&1; then
    hf auth whoami >/dev/null
  fi
  mkdir -p "${state_root}"
  # shellcheck source=deploy/ingestion/repository-sync.sh
  source "${script_dir}/repository-sync.sh"
  log "Preparing the persistent Hugging Face dataset checkout."
  prepare_data_repository
elif [ ! -d "${DATA_REPO_ROOT}" ]; then
  log "DATA_REPO_ROOT does not exist while repository sync is disabled: ${DATA_REPO_ROOT}"
  exit 1
fi

log "Validating ${config_path}."
"${python_command}" -m deploy.ingestion.run_matrix \
  --config "${config_path}" --validate-only

if [ "${prepare_only}" = true ]; then
  log "Preparation completed."
  exit 0
fi

log "Starting the ingestion matrix supervisor."
exec "${python_command}" -m deploy.ingestion.run_matrix --config "${config_path}"
