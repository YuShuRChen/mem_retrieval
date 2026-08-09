#!/usr/bin/env bash

set -uo pipefail

MODELS="${MODELS:-gemma qwen3-small gpt-oss}"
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

upload_root_for_model() {
  local model="$1"
  if [ "${model}" = "gemma" ]; then
    printf '%s\n' "/state/hf-upload"
  else
    printf '%s\n' "/state/hf-upload-${model}"
  fi
}

launch_model() {
  local model="$1"
  local upload_root
  upload_root="$(upload_root_for_model "${model}")"

  supervisor_log "Launching ${model} with upload root ${upload_root}."
  MODEL="${model}" \
  JOB_NAME="tree-ingestion-locomo-multi-${model}" \
  HF_UPLOAD_ROOT="${upload_root}" \
  OUTPUT_RELATIVE_ROOT="locomo/locomo10/tag_graph/openai/${model}" \
  SKIP_DEPENDENCY_INSTALL=true \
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
  local upload_root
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
    upload_root="$(upload_root_for_model "${model}")"
    output_root="${upload_root}/locomo/locomo10/tag_graph/openai/${model}"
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
  OUTPUT_ROOT="/state" \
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

  supervisor_log "Installing shared dependencies before launching: ${MODELS}."
  if ! [[ "${PROGRESS_EMAIL_INTERVAL_SECONDS}" =~ ^[1-9][0-9]*$ ]]; then
    supervisor_log "PROGRESS_EMAIL_INTERVAL_SECONDS must be a positive integer."
    notify_supervisor_error "Multi-model runner has an invalid progress email interval."
    return 1
  fi
  if ! validate_configuration || ! install_dependencies; then
    supervisor_log "Shared setup failed."
    notify_supervisor_error "Multi-model runner setup failed before ingestion started."
    return 1
  fi

  local model
  for model in ${MODELS}; do
    launch_model "${model}"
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
