#!/usr/bin/env bash
# Keep the qwen3-small core-types v2 extraction (500 cases, LongMemEval-S
# cleaned) alive on the multi-key NRP path.
#
# Keys: none are passed on the command line. environment_api_keys() in
# ingest_benchmark.py collects every numbered OPENAI_API_KEY_<N> from the
# environment, so sourcing .env is enough and no secret lands in `ps` output.
# Note that the resolver ignores the unnumbered OPENAI_API_KEY entirely once
# any numbered key exists -- .env currently has _2.._10 (9 keys) and no _1, so
# the unnumbered key sits unused and gemma keeps it to itself. --workers is
# per key, so 8 here means 9 x 8 = 72 concurrent workers.
#
# Output root is .../qwen3-small/four_pass_hierarchical_v2, NOT
# .../qwen3-small. The unversioned directory holds the 2026-06 corpus (500
# cases, 115709 notes) behind the paper's qwen3-small numbers, and every one of
# those cases predates ingestion manifests. Pointing a run at it makes
# longmemeval_runtime.py's resume guard reject all 500 cases on sight, which is
# how the gpt-oss rerun burned a week, so the versioned subdirectory keeps the
# old corpus untouched and gives the new run a clean path.
#
# Unlike gptoss_key2_monitor.sh this one exits once the run reports completion.
# That monitor relaunches unconditionally, so a finished run gets started over
# on the next poll; here the log is checked past the offset recorded at launch
# and the loop stops when the run has printed its summary.
#
# Usage: nohup bash scripts/lab_server/qwen3_small_v2_monitor.sh \
#          >> logs/qwen3_small_v2_monitor.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../.."

set -a; . ./.env 2>/dev/null; set +a
: "${OPENAI_API_KEY_2:?set the numbered OPENAI_API_KEY_<N> values in .env}"

POLL_SECS="${POLL_SECS:-120}"
WORKERS="${WORKERS:-8}"
RUN_LOG="logs/qwen3_small_v2.log"
PAT="ingest_benchmark.*--model qwen3-small"
PYTHON=".venv310/bin/python3"
OUT_ROOT="data/longmemeval/longmemeval_s_cleaned/tag_graph/openai/qwen3-small/four_pass_hierarchical_v2"

# Byte offset of the run log when the current attempt started, so completion is
# judged from this attempt's output rather than an earlier run's summary.
launch_offset=0

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

log_size() { wc -c < "$RUN_LOG" 2>/dev/null | tr -d ' ' || echo 0; }

launch() {
  launch_offset=$(log_size)
  nohup "$PYTHON" -m src.evaluations.ingest_benchmark \
    --benchmark longmemeval \
    --dataset benchmark/longmemeval/longmemeval_s_cleaned.json \
    --output-root "$OUT_ROOT" \
    --provider openai --model qwen3-small \
    --workers "$WORKERS" \
    --limit 500 \
    --ingestion-mode four-pass \
    --retry-failed-cases-until-complete \
    --case-attempts 3 --validation-attempts 3 --request-timeout 145 \
    >> "$RUN_LOG" 2>&1 &
  disown
}

run_finished() {
  # True when this attempt printed its end-of-run summary.
  tail -c "+$((launch_offset + 1))" "$RUN_LOG" 2>/dev/null \
    | grep -q "Ingestion successfully completed"
}

started_cases() {
  find "$OUT_ROOT" -name ingestion_manifest.json 2>/dev/null | wc -l | tr -d ' '
}

# An already-running extraction is adopted rather than duplicated. Its output
# is not ours to measure, so completion is judged from the whole log instead.
if pgrep -f "$PAT" >/dev/null 2>&1; then
  log "adopting running qwen3-small extraction (pid $(pgrep -f "$PAT" | tr '\n' ' '))"
  launch_offset=0
else
  log "no qwen3-small extraction running, starting one"
  launch
fi

log "monitor started, polling every ${POLL_SECS}s (${WORKERS} workers/key)"

while true; do
  sleep "$POLL_SECS"

  if pgrep -f "$PAT" >/dev/null 2>&1; then
    continue
  fi

  if run_finished; then
    log "run reported completion ($(started_cases)/500 cases started); monitor exiting"
    tail -c "+$((launch_offset + 1))" "$RUN_LOG" 2>/dev/null \
      | grep "Ingestion successfully completed" | tail -1
    exit 0
  fi

  log "extraction died without completing ($(started_cases)/500 started), checking NRP"
  if ! curl -s -m 10 https://ellm.nrp-nautilus.io/v1/models >/dev/null 2>&1; then
    log "NRP unreachable, skipping relaunch this cycle"
    continue
  fi

  log "relaunching (cases with a manifest resume, the rest start fresh)"
  launch
  sleep 20
  log "qwen3-small processes now: $(pgrep -f "$PAT" 2>/dev/null | wc -l | tr -d ' ')"
done
