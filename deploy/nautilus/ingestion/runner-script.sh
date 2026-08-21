#!/usr/bin/env bash

set -uo pipefail

HF_DATASET_REPO="${HF_DATASET_REPO:-TGMR/four_pass_ingestion}"
DATA_REPO_ROOT="${DATA_REPO_ROOT:-/state/four_pass_ingestion}"
OUTPUT_RELATIVE_ROOT="${OUTPUT_RELATIVE_ROOT:-locomo/locomo10/tag_graph/openai/gemma}"
BENCHMARK="${BENCHMARK:-locomo}"
DATASET_PATH="${DATASET_PATH:-benchmark/locomo/data/locomo10.json}"
PROVIDER="${PROVIDER:-openai}"
MODEL="${MODEL:-gemma}"
API_URL="${API_URL:-}"
WORKERS="${WORKERS:-1}"
API_KEY_START="${API_KEY_START:-}"
API_KEY_END="${API_KEY_END:-}"
LIMIT="${LIMIT:-10}"
INGESTION_MODE="${INGESTION_MODE:-four-pass}"
PROVIDER_ATTEMPTS="${PROVIDER_ATTEMPTS:-3}"
CASE_ATTEMPTS="${CASE_ATTEMPTS:-3}"
VALIDATION_ATTEMPTS="${VALIDATION_ATTEMPTS:-3}"
DEFERRED_MAX_ATTEMPTS="${DEFERRED_MAX_ATTEMPTS:-3}"
REQUEST_TIMEOUT="${REQUEST_TIMEOUT:-120}"
MODEL_CONTEXT_LIMIT="${MODEL_CONTEXT_LIMIT:-}"
MODEL_OUTPUT_LIMIT="${MODEL_OUTPUT_LIMIT:-}"
HF_SYNC_INTERVAL_SECONDS="${HF_SYNC_INTERVAL_SECONDS:-900}"
EMAIL_REQUIRED="${EMAIL_REQUIRED:-true}"
SKIP_DEPENDENCY_INSTALL="${SKIP_DEPENDENCY_INSTALL:-false}"
SKIP_REPOSITORY_PREPARE="${SKIP_REPOSITORY_PREPARE:-false}"
RUN_LOG_FILE="${RUN_LOG_FILE:-}"

OUTPUT_ROOT="${DATA_REPO_ROOT}/${OUTPUT_RELATIVE_ROOT}"
RUN_STARTED_AT="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
INGESTION_PID=""
SIGNAL_NAME=""

source deploy/nautilus/ingestion/repository-sync.sh

log() {
  printf '%s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"
}

configure_output_logging() {
  if [ -z "${RUN_LOG_FILE}" ]; then
    return 0
  fi
  mkdir -p "$(dirname "${RUN_LOG_FILE}")" || return 1
  exec > >(sed -u "s/^/[${MODEL}] /" | tee -a "${RUN_LOG_FILE}") 2>&1
}

has_provider_key() {
  local key_prefix
  local variable_name

  case "${PROVIDER}" in
    openai) key_prefix="OPENAI_API_KEY" ;;
    gemini) key_prefix="GEMINI_API_KEY" ;;
    *) return 1 ;;
  esac

  while IFS= read -r variable_name; do
    if [ -n "${!variable_name:-}" ]; then
      return 0
    fi
  done < <(compgen -A variable "${key_prefix}")
  return 1
}

validate_configuration() {
  if [ -z "${HF_TOKEN:-}" ]; then
    log "[CONFIG ERROR] HF_TOKEN is required for durable checkpoints."
    return 1
  fi

  case "${PROVIDER}" in
    openai|gemini)
      if ! has_provider_key; then
        log "[CONFIG ERROR] No provider API key or numbered provider API keys were provided for ${PROVIDER}."
        return 1
      fi
      ;;
    vllm|lmstudio|mock)
      ;;
    *)
      log "[CONFIG ERROR] Unsupported provider: ${PROVIDER}"
      return 1
      ;;
  esac

  if [ -z "${OUTPUT_RELATIVE_ROOT}" ] \
    || [[ "${OUTPUT_RELATIVE_ROOT}" = /* ]] \
    || [[ "${OUTPUT_RELATIVE_ROOT}" =~ (^|/)\.\.?(/|$) ]]; then
    log "[CONFIG ERROR] OUTPUT_RELATIVE_ROOT must be a safe non-empty relative path."
    return 1
  fi

  if ! [[ "${WORKERS}" =~ ^[1-9][0-9]*$ ]]; then
    log "[CONFIG ERROR] WORKERS must be a positive integer."
    return 1
  fi
  if { [ -n "${API_KEY_START}" ] && [ -z "${API_KEY_END}" ]; } \
    || { [ -z "${API_KEY_START}" ] && [ -n "${API_KEY_END}" ]; }; then
    log "[CONFIG ERROR] API_KEY_START and API_KEY_END must be supplied together."
    return 1
  fi
  if [ -n "${API_KEY_START}" ]; then
    if ! [[ "${API_KEY_START}" =~ ^[1-9][0-9]*$ ]] \
      || ! [[ "${API_KEY_END}" =~ ^[1-9][0-9]*$ ]] \
      || [ "${API_KEY_END}" -lt "${API_KEY_START}" ]; then
      log "[CONFIG ERROR] API key range must be positive and inclusive."
      return 1
    fi
  fi
  if ! [[ "${DEFERRED_MAX_ATTEMPTS}" =~ ^[1-9][0-9]*$ ]]; then
    log "[CONFIG ERROR] DEFERRED_MAX_ATTEMPTS must be a positive integer."
    return 1
  fi
  if ! [[ "${MODEL_CONTEXT_LIMIT}" =~ ^[1-9][0-9]*$ ]]; then
    log "[CONFIG ERROR] MODEL_CONTEXT_LIMIT must be a positive integer."
    return 1
  fi
  if ! [[ "${MODEL_OUTPUT_LIMIT}" =~ ^[1-9][0-9]*$ ]]; then
    log "[CONFIG ERROR] MODEL_OUTPUT_LIMIT must be a positive integer."
    return 1
  fi
  if ! [[ "${HF_SYNC_INTERVAL_SECONDS}" =~ ^[1-9][0-9]*$ ]]; then
    log "[CONFIG ERROR] HF_SYNC_INTERVAL_SECONDS must be a positive integer."
    return 1
  fi
}

install_dependencies() {
  log "[SETUP] Installing the repository and Hugging Face client."
  python -m pip install --quiet --upgrade pip || return 1
  python -m pip install --quiet -e . || return 1
  python -m pip install --quiet --upgrade "huggingface_hub[hf_xet]" || return 1
  hf auth whoami >/dev/null || {
    log "[SETUP ERROR] HF_TOKEN could not authenticate with Hugging Face."
    return 1
  }
}

prepare_dependencies() {
  if [ "${SKIP_DEPENDENCY_INSTALL}" = "true" ]; then
    log "[SETUP] Reusing dependencies installed by the multi-model supervisor."
    return 0
  fi
  install_dependencies
}

prepare_output_repository() {
  if [ "${SKIP_REPOSITORY_PREPARE}" = "true" ]; then
    if [ ! -d "${DATA_REPO_ROOT}/.git" ]; then
      log "[SETUP ERROR] The supervisor did not prepare ${DATA_REPO_ROOT}."
      return 1
    fi
  else
    prepare_data_repository || return 1
  fi
  mkdir -p "${OUTPUT_ROOT}"
}

upload_checkpoint() {
  local phase="$1"
  log "[SYNC] Starting ${phase} Git checkpoint for ${BENCHMARK}/${MODEL}."
  if repository_checkpoint "${phase}" "${BENCHMARK}/${MODEL}"; then
    log "[SYNC] ${phase} Git checkpoint completed."
  else
    log "[SYNC ERROR] ${phase} Git checkpoint failed."
    return 1
  fi
}

checkpoint_loop() {
  local watched_pid="$1"
  local elapsed=0

  while kill -0 "${watched_pid}" 2>/dev/null; do
    sleep 5
    elapsed=$((elapsed + 5))
    if [ "${elapsed}" -ge "${HF_SYNC_INTERVAL_SECONDS}" ]; then
      if kill -0 "${watched_pid}" 2>/dev/null; then
        upload_checkpoint "periodic" || true
      fi
      elapsed=0
    fi
  done
}

send_notification() {
  local status="$1"
  local exit_code="$2"
  local detail="$3"

  if [ -z "${SMTP_HOST:-}" ] || [ -z "${EMAIL_TO:-}" ]; then
    log "[EMAIL ERROR] SMTP_HOST and EMAIL_TO are required to send notifications."
    [ "${EMAIL_REQUIRED}" != "true" ]
    return
  fi

  python deploy/nautilus/ingestion/send_email.py \
    --status "${status}" \
    --exit-code "${exit_code}" \
    --started-at "${RUN_STARTED_AT}" \
    --finished-at "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
    --detail "${detail}"
}

on_signal() {
  SIGNAL_NAME="$1"
  log "[SIGNAL] Received ${SIGNAL_NAME}; asking ingestion to stop."
  if [ -n "${INGESTION_PID}" ] && kill -0 "${INGESTION_PID}" 2>/dev/null; then
    kill -TERM "${INGESTION_PID}" 2>/dev/null || true
  fi
}

run_ingestion() {
  local -a command=(
    python deploy/nautilus/ingestion/run_ingestion_checked.py
    --benchmark "${BENCHMARK}"
    --dataset "${DATASET_PATH}"
    --output-root "${OUTPUT_ROOT}"
    --provider "${PROVIDER}"
    --model "${MODEL}"
    --workers "${WORKERS}"
    --limit "${LIMIT}"
    --ingestion-mode "${INGESTION_MODE}"
    --provider-attempts "${PROVIDER_ATTEMPTS}"
    --case-attempts "${CASE_ATTEMPTS}"
    --validation-attempts "${VALIDATION_ATTEMPTS}"
    --request-timeout "${REQUEST_TIMEOUT}"
    --model-context-limit "${MODEL_CONTEXT_LIMIT}"
    --model-output-limit "${MODEL_OUTPUT_LIMIT}"
    --deferred-max-attempts "${DEFERRED_MAX_ATTEMPTS}"
    --retry-failed-cases-until-complete
  )

  if [ -n "${API_URL}" ]; then
    command+=(--url "${API_URL}")
  fi
  if [ -n "${API_KEY_START}" ]; then
    command+=(--api-key-start "${API_KEY_START}" --api-key-end "${API_KEY_END}")
  fi

  log "[RUN] Starting ${BENCHMARK} ingestion with ${PROVIDER}/${MODEL}."
  log "[RUN] Output: ${OUTPUT_ROOT}; workers per API key: ${WORKERS}."
  "${command[@]}" &
  INGESTION_PID=$!

  checkpoint_loop "${INGESTION_PID}" &
  local checkpoint_pid=$!

  wait "${INGESTION_PID}"
  local ingestion_status=$?
  INGESTION_PID=""
  wait "${checkpoint_pid}" || true
  return "${ingestion_status}"
}

main() {
  local ingestion_status=1
  local final_status=1
  local outcome="ERROR"
  local detail="Runner setup failed before ingestion started."

  if ! configure_output_logging; then
    log "[SETUP ERROR] Could not configure the persistent model log."
    return 1
  fi

  log "[START] Nautilus CPU ingestion Job started."

  if validate_configuration && prepare_dependencies && prepare_output_repository; then
    run_ingestion
    ingestion_status=$?
    if [ -n "${SIGNAL_NAME}" ]; then
      outcome="ERROR"
      detail="Job was terminated by signal ${SIGNAL_NAME}."
      final_status=143
    elif [ "${ingestion_status}" -eq 0 ]; then
      outcome="SUCCESS"
      detail="Ingestion ended naturally with exit code 0."
      final_status=0
    else
      outcome="ERROR"
      detail="Ingestion exited with code ${ingestion_status}."
      final_status="${ingestion_status}"
    fi
  fi

  if ! upload_checkpoint "final"; then
    outcome="ERROR"
    detail="${detail} The final Hugging Face Git checkpoint failed."
    final_status=1
  fi

  if ! send_notification "${outcome}" "${final_status}" "${detail}"; then
    log "[EMAIL ERROR] Notification could not be sent."
    if [ "${EMAIL_REQUIRED}" = "true" ]; then
      final_status=1
    fi
  fi

  log "[END] ${outcome}: ${detail}"
  return "${final_status}"
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  trap 'on_signal TERM' TERM
  trap 'on_signal INT' INT

  main
  exit $?
fi
