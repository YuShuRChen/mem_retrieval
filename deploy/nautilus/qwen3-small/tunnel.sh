#!/usr/bin/env bash

set -uo pipefail

namespace="${NAUTILUS_NAMESPACE:-ecepxie}"
service="${NAUTILUS_MODEL_SERVICE:-tree-qwen3-small-vllm}"
local_port="${NAUTILUS_MODEL_LOCAL_PORT:-18000}"
remote_port="${NAUTILUS_MODEL_REMOTE_PORT:-8000}"
reconnect_seconds="${NAUTILUS_TUNNEL_RECONNECT_SECONDS:-2}"
stopping=0

stop_tunnel() {
  stopping=1
}

trap stop_tunnel INT TERM

printf 'Private model URL: http://127.0.0.1:%s/v1\n' "${local_port}"
printf 'Forwarding service/%s in namespace %s. Press Ctrl-C to stop.\n' \
  "${service}" "${namespace}"

while (( stopping == 0 )); do
  kubectl -n "${namespace}" port-forward --address 127.0.0.1 \
    "service/${service}" "${local_port}:${remote_port}"
  exit_code=$?

  if (( stopping != 0 )); then
    break
  fi

  printf 'Tunnel exited with status %s; reconnecting in %ss...\n' \
    "${exit_code}" "${reconnect_seconds}" >&2
  sleep "${reconnect_seconds}"
done

printf 'Tunnel stopped.\n'
