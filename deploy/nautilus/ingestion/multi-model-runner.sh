#!/usr/bin/env bash

set -uo pipefail

MODELS="${MODELS:-gemma qwen3-small gpt-oss}"
DATA_REPO_ROOT="${DATA_REPO_ROOT:-/state/four_pass_ingestion}"
OUTPUT_RELATIVE_BASE="${OUTPUT_RELATIVE_BASE:-locomo/locomo10/tag_graph/openai}"
API_KEYS_PER_MODEL="${API_KEYS_PER_MODEL:-4}"
MAX_TOTAL_PROVIDER_WORKERS="${MAX_TOTAL_PROVIDER_WORKERS:-8}"
PROGRESS_EMAIL_INTERVAL_SECONDS="${PROGRESS_EMAIL_INTERVAL_SECONDS:-3600}"
SUPERVISOR_STARTED_AT="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
RUNNER_SCRIPT="deploy/nautilus/ingestion/runner-script.sh"
CHILD_PIDS=()
CHILD_MODELS=()
PROGRESS_EMAIL_PID=""
TERMINATED="false"

supervisor_log() {
  printf '%s [SUPERVISOR] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"
}

notify_supervisor_error() {
  python deploy/nautilus/ingestion/send_email.py \
    --status ERROR \
    --exit-code 1 \
    --started-at "${SUPERVISOR_STARTED_AT}" \
    --finished-at "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
    --detail "$1" || true
}

terminate_children() {
  TERMINATED="true"
  supervisor_log "Termination requested; forwarding SIGTERM to model runners."
  local pid
  for pid in "${CHILD_PIDS[@]}"; do
    if kill -0 "${pid}" 2>/dev/null; then
      kill -TERM "${pid}" 2>/dev/null || true
    fi
  done
  if [ -n "${PROGRESS_EMAIL_PID}" ] && kill -0 "${PROGRESS_EMAIL_PID}" 2>/dev/null; then
    kill -TERM "${PROGRESS_EMAIL_PID}" 2>/dev/null || true
  fi
}

launch_model() {
  local model="$1"
  local api_key_start="$2"
  local api_key_end="$3"

  supervisor_log "Launching ${model} with API key slots ${api_key_start}-${api_key_end}."
  MODEL="${model}" \
  JOB_NAME="tree-ingestion-locomo-multi-${model}" \
  OUTPUT_RELATIVE_ROOT="${OUTPUT_RELATIVE_BASE}/${model}" \
  API_KEY_START="${api_key_start}" \
  API_KEY_END="${api_key_end}" \
  SKIP_DEPENDENCY_INSTALL=true \
  SKIP_REPOSITORY_PREPARE=true \
  RUN_LOG_FILE="/state/ingestion-logs/${model}.log" \
    bash "${RUNNER_SCRIPT}" &
  CHILD_PIDS+=("$!")
  CHILD_MODELS+=("${model}")
}

count_matching_files() {
  local root="$1"
  local pattern="$2"
  find "${root}" -type f -name "${pattern}" -print 2>/dev/null \
    | wc -l \
    | tr -d ' '
}

count_failure_records() {
  local root="$1"
  find "${root}" -type f -name ingestion.log -exec \
    grep -hE '\[(CASE TERMINAL|RUN FATAL)\]' {} + 2>/dev/null \
    | wc -l \
    | tr -d ' '
}

latest_case_progress() {
  local model="$1"
  local log_file="/state/ingestion-logs/${model}.log"
  local progress
  progress="$(grep -Eo '\[[0-9]+/[0-9]+\] done' "${log_file}" 2>/dev/null \
    | tail -n 1 || true)"
  if [ -z "${progress}" ]; then
    printf '%s\n' "0/${LIMIT}"
    return
  fi
  progress="${progress#[}"
  printf '%s\n' "${progress%] done}"
}

render_progress_dashboard() {
  local index
  local model
  local pid
  local state
  local output_root

  printf 'Hourly progress dashboard at %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  printf 'Pod: %s/%s\n\n' "${POD_NAMESPACE:-unknown}" "${POD_NAME:-unknown}"
  printf '%-13s %-13s %-9s %-8s %-8s %-16s %-14s\n' \
    MODEL PROCESS CASES STARTED NOTES FAILED-ARTIFACTS TERMINAL/FATAL
  printf '%-13s %-13s %-9s %-8s %-8s %-16s %-14s\n' \
    '-------------' '-------------' '---------' '--------' '--------' '----------------' '--------------'

  for index in "${!CHILD_PIDS[@]}"; do
    model="${CHILD_MODELS[${index}]}"
    pid="${CHILD_PIDS[${index}]}"
    if kill -0 "${pid}" 2>/dev/null; then
      state="RUNNING(${pid})"
    else
      state="FINISHED(${pid})"
    fi
    output_root="${DATA_REPO_ROOT}/${OUTPUT_RELATIVE_BASE}/${model}"
    printf '%-13s %-13s %-9s %-8s %-8s %-16s %-14s\n' \
      "${model}" \
      "${state}" \
      "$(latest_case_progress "${model}")" \
      "$(count_matching_files "${output_root}" ingestion_manifest.json)" \
      "$(count_matching_files "${output_root}" '*.md')" \
      "$(count_matching_files "${output_root}" '*.failed-*')" \
      "$(count_failure_records "${output_root}")"
  done

  printf '\nHugging Face: https://huggingface.co/datasets/%s\n' "${HF_DATASET_REPO}"
}

send_progress_email() {
  local dashboard
  dashboard="$(render_progress_dashboard)"
  JOB_NAME="tree-ingestion-locomo-multi" \
  MODEL="multi" \
  OUTPUT_ROOT="${DATA_REPO_ROOT}" \
    python deploy/nautilus/ingestion/send_email.py \
      --status PROGRESS \
      --exit-code 0 \
      --started-at "${SUPERVISOR_STARTED_AT}" \
      --finished-at "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
      --detail "${dashboard}"
}

progress_email_loop() {
  while true; do
    sleep "${PROGRESS_EMAIL_INTERVAL_SECONDS}" || return 0
    if ! send_progress_email; then
      supervisor_log "Hourly progress email could not be sent; ingestion will continue."
    else
      supervisor_log "Hourly progress email sent."
    fi
  done
}

wait_for_child() {
  local pid="$1"
  local child_status

  while true; do
    wait "${pid}"
    child_status=$?
    if kill -0 "${pid}" 2>/dev/null; then
      supervisor_log "Wait was interrupted; continuing to wait for runner PID ${pid}."
      continue
    fi
    return "${child_status}"
  done
}

main() {
  # Source functions without executing the single-model entry point.
  source "${RUNNER_SCRIPT}"

  supervisor_log "Validating shared configuration for: ${MODELS}."
  if ! [[ "${PROGRESS_EMAIL_INTERVAL_SECONDS}" =~ ^[1-9][0-9]*$ ]]; then
    supervisor_log "PROGRESS_EMAIL_INTERVAL_SECONDS must be a positive integer."
    notify_supervisor_error "Multi-model runner has an invalid progress email interval."
    return 1
  fi
  if [ -z "${OUTPUT_RELATIVE_BASE}" ] \
    || [[ "${OUTPUT_RELATIVE_BASE}" = /* ]] \
    || [[ "${OUTPUT_RELATIVE_BASE}" =~ (^|/)\.\.?(/|$) ]]; then
    supervisor_log "OUTPUT_RELATIVE_BASE must be a safe non-empty relative path."
    notify_supervisor_error "Multi-model runner has an invalid output-relative base."
    return 1
  fi
  if ! [[ "${API_KEYS_PER_MODEL}" =~ ^[1-9][0-9]*$ ]] \
    || ! [[ "${MAX_TOTAL_PROVIDER_WORKERS}" =~ ^[1-9][0-9]*$ ]]; then
    supervisor_log "API_KEYS_PER_MODEL and MAX_TOTAL_PROVIDER_WORKERS must be positive integers."
    notify_supervisor_error "Multi-model runner has invalid concurrency limits."
    return 1
  fi
  if ! validate_configuration; then
    supervisor_log "Shared configuration validation failed."
    notify_supervisor_error "Multi-model runner configuration is invalid."
    return 1
  fi

  local -a configured_models=()
  read -r -a configured_models <<< "${MODELS}"
  if [ "${#configured_models[@]}" -eq 0 ]; then
    supervisor_log "MODELS must contain at least one model identifier."
    notify_supervisor_error "Multi-model runner has no configured models."
    return 1
  fi

  local total_provider_workers
  total_provider_workers=$((${#configured_models[@]} * API_KEYS_PER_MODEL * WORKERS))
  if [ "${total_provider_workers}" -gt "${MAX_TOTAL_PROVIDER_WORKERS}" ]; then
    supervisor_log "Configured concurrency ${total_provider_workers} exceeds limit ${MAX_TOTAL_PROVIDER_WORKERS}."
    notify_supervisor_error "Multi-model runner exceeds its total provider-worker limit."
    return 1
  fi

  supervisor_log "Installing shared dependencies before launching ${total_provider_workers} provider workers."
  if ! install_dependencies || ! prepare_data_repository; then
    supervisor_log "Shared setup failed."
    notify_supervisor_error "Multi-model runner setup failed before ingestion started."
    return 1
  fi

  local index
  local model
  local api_key_start
  local api_key_end
  for index in "${!configured_models[@]}"; do
    model="${configured_models[${index}]}"
    api_key_start=$((index * API_KEYS_PER_MODEL + 1))
    api_key_end=$((api_key_start + API_KEYS_PER_MODEL - 1))
    launch_model "${model}" "${api_key_start}" "${api_key_end}"
  done

  progress_email_loop &
  PROGRESS_EMAIL_PID="$!"

  local overall_status=0
  local child_status
  local pid
  for pid in "${CHILD_PIDS[@]}"; do
    wait_for_child "${pid}"
    child_status=$?
    if [ "${child_status}" -ne 0 ]; then
      overall_status="${child_status}"
    fi
  done

  if kill -0 "${PROGRESS_EMAIL_PID}" 2>/dev/null; then
    kill -TERM "${PROGRESS_EMAIL_PID}" 2>/dev/null || true
  fi
  wait "${PROGRESS_EMAIL_PID}" 2>/dev/null || true
  PROGRESS_EMAIL_PID=""

  if [ "${TERMINATED}" = "true" ]; then
    return 143
  fi
  return "${overall_status}"
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  trap terminate_children TERM INT
  main
  exit $?
fi
