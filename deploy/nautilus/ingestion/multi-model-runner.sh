#!/usr/bin/env bash

set -uo pipefail

MODELS="${MODELS:-gemma qwen3-small gpt-oss}"
SUPERVISOR_STARTED_AT="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
RUNNER_SCRIPT="deploy/nautilus/ingestion/runner-script.sh"
CHILD_PIDS=()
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
}

launch_model() {
  local model="$1"
  local upload_root
  if [ "${model}" = "gemma" ]; then
    upload_root="/state/hf-upload"
  else
    upload_root="/state/hf-upload-${model}"
  fi

  supervisor_log "Launching ${model} with upload root ${upload_root}."
  MODEL="${model}" \
  JOB_NAME="tree-ingestion-locomo-multi-${model}" \
  HF_UPLOAD_ROOT="${upload_root}" \
  OUTPUT_RELATIVE_ROOT="locomo/locomo10/tag_graph/openai/${model}" \
  SKIP_DEPENDENCY_INSTALL=true \
    bash "${RUNNER_SCRIPT}" &
  CHILD_PIDS+=("$!")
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
  if ! validate_configuration || ! install_dependencies; then
    supervisor_log "Shared setup failed."
    notify_supervisor_error "Multi-model runner setup failed before ingestion started."
    return 1
  fi

  local model
  for model in ${MODELS}; do
    launch_model "${model}"
  done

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
