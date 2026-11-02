#!/usr/bin/env bash

set -euo pipefail

# Nautilus only supplies environment/PVC configuration. All execution,
# benchmark preparation, checkpointing, and publication use the shared runner.
config_path="${RUN_CONFIG_PATH:-deploy/ingestion/run-config.yaml}"
exec bash deploy/ingestion/launch.sh --config "${config_path}"
