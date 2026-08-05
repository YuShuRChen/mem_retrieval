#!/usr/bin/env bash

set -euo pipefail

echo "============================================================"
echo " Starting Nautilus Continuous Ingestion Runner"
echo " Time: $(date)"
echo "============================================================"

HF_DATASET_REPO="${HF_DATASET_REPO:-TGMR/four_pass_ingestion}"
BENCHMARK="${BENCHMARK:-longmemeval}"
DATASET_PATH="${DATASET_PATH:-benchmark/longmemeval/longmemeval_s_cleaned.json}"
OUTPUT_ROOT="${OUTPUT_ROOT:-data/longmemeval/longmemeval_s_cleaned/tag_graph/openai/qwen3-small}"
PROVIDER="${PROVIDER:-openai}"
MODEL="${MODEL:-qwen3-small}"
API_URL="${API_URL:-http://tree-qwen3-small-vllm.ecepxie.svc.cluster.local:8000/v1}"
API_KEY="${API_KEY:-EMPTY}"
WORKERS="${WORKERS:-16}"
LIMIT="${LIMIT:-500}"
INGESTION_MODE="${INGESTION_MODE:-four-pass}"
SYNC_INTERVAL_SECONDS="${SYNC_INTERVAL_SECONDS:-60}"

# 1. Install & setup Hugging Face CLI if needed
echo "[1/4] Checking Python environment and dependencies..."
python -m pip install --quiet --upgrade pip
python -m pip install --quiet -e .
python -m pip install --quiet huggingface_hub

# 2. Authenticate Hugging Face CLI if HF_TOKEN is present
if [ -n "${HF_TOKEN:-}" ]; then
  echo "[2/4] Authenticating with Hugging Face..."
  huggingface-cli login --token "$HF_TOKEN"
else
  echo "[2/4] WARNING: HF_TOKEN not set. Uploads may fail if dataset is private."
fi

# Function to upload data/ directory to Hugging Face Dataset
upload_to_huggingface() {
  if [ -d "data" ] && [ -n "$(ls -A data 2>/dev/null)" ]; then
    echo "[SYNC] Uploading data/ directory to Hugging Face Dataset (${HF_DATASET_REPO})..."
    huggingface-cli upload "${HF_DATASET_REPO}" ./data / --repo-type dataset || {
      echo "[SYNC WARNING] Upload failed; will retry on next iteration."
    }
  else
    echo "[SYNC] No files in data/ directory to upload yet."
  fi
}

echo "[3/4] Starting Ingestion Loop..."

while true; do
  echo "------------------------------------------------------------"
  echo " Running Ingestion Task at $(date)"
  echo " Benchmark:    ${BENCHMARK}"
  echo " Dataset:      ${DATASET_PATH}"
  echo " Output Root:  ${OUTPUT_ROOT}"
  echo " Provider:     ${PROVIDER} (${MODEL})"
  echo " Endpoint:     ${API_URL}"
  echo "------------------------------------------------------------"

  python -m src.evaluations.ingest_benchmark \
    --benchmark "${BENCHMARK}" \
    --dataset "${DATASET_PATH}" \
    --output-root "${OUTPUT_ROOT}" \
    --provider "${PROVIDER}" \
    --model "${MODEL}" \
    --api-key "${API_KEY}" \
    --url "${API_URL}" \
    --request-timeout 120 \
    --workers "${WORKERS}" \
    --limit "${LIMIT}" \
    --ingestion-mode "${INGESTION_MODE}" \
    --retry-failed-cases-until-complete || {
      echo "[RUNNER] Ingestion exited with code $?. Will upload current progress and retry..."
    }

  # 4. Sync output to Hugging Face Dataset
  upload_to_huggingface

  echo "[RUNNER] Sleeping ${SYNC_INTERVAL_SECONDS}s before next loop..."
  sleep "${SYNC_INTERVAL_SECONDS}"
done
