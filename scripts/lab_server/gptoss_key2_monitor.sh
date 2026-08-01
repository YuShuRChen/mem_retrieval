#!/usr/bin/env bash
# Keep the NRP gpt-oss-120b targeted rerun (134 core-type cases) alive, using
# OPENAI_API_KEY_2 only.
#
# Why key2, single-lane: gemma's own extraction is concurrently running on
# OPENAI_API_KEY (key1) via gemma_monitor.sh. Splitting gpt-oss across both
# keys here would put a second lane back on key1, stacking on top of gemma's
# load. Using key2 alone keeps the two jobs on independent key quotas.
#
# Why 4 workers: the 2026-07-24 incident (see run_nrp_120b_extraction.sh) ran
# this exact 134-case set at 16 workers/lane x 2 lanes (32 total) and got 0
# successes across both lanes -- 110/133 FAILED, all RetryError/408/timeout.
# The monitor that was supposed to keep that alive also died the same day and
# was never restarted, so this rerun has been fully stalled since. Restarting
# at 4 workers (the same conservative number gpt-oss's own script fell back
# to) rather than 16, on a single lane, on the previously-unused key.
#
# Notes already on disk survive and resume skips them: the new ingestion
# pipeline's taggraph_store.py uses the same `{date}-{turn:03d}-*.md` prefix
# glob check as the old (pre-merge) script, so a restart loses time, not data.
#
# 2026-07-31: that "restart loses time, not data" claim held only for notes
# written after manifests existed. 103 of the 134 cases still held 7/23-7/24
# pre-manifest notes, and longmemeval_runtime.py's resume guard rejects a case
# outright when it finds .md files but no ingestion_manifest.json -- so every
# relaunch burned the same 103 cases on "Resume rejected" without ever calling
# the provider (run tally: Success 14, Failed 120). Those directories were
# moved to four_pass_hierarchical_v2_stale_premanifest_backup_20260731/ so the
# cases re-extract from scratch; the 31 cases that already carry a manifest
# resume normally.
#
# --retry-failed-cases-until-complete: the other half of that run's failures
# were NRP timeouts/connection errors, which previously ended the case for good
# once the 3x case-level retry was spent, leaving the monitor to relaunch the
# whole process. failure_policy.py now classifies transient and structural
# errors as DEFER_CASE, so they come back in deferred rounds within the same
# run (120s initial wait, 2x backoff, 600s cap). Deterministic failures such as
# the resume guard stay TERMINAL_CASE and are not retried.
#
# Uses the current (post-merge) ingest_benchmark.py, NOT the old
# longmemeval_to_taggraph.py: that module imports
# src.evaluations.longmemeval_ingestion, which no longer exists on disk (only
# still works for the already-running gemma process because it was imported
# into memory before the merge). ingest_benchmark.py has no --question-types
# flag, so case selection here is via a pre-filtered dataset file
# (longmemeval_s_cleaned_core134.json, the same 134 single-session-assistant +
# knowledge-update cases) instead of --question-types.
#
# Usage: nohup bash scripts/lab_server/gptoss_key2_monitor.sh > logs/gptoss_key2_monitor.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../.."

set -a; . ./.env 2>/dev/null; set +a
: "${OPENAI_API_KEY_2:?set OPENAI_API_KEY_2 in .env}"

POLL_SECS="${POLL_SECS:-120}"
WORKERS="${WORKERS:-4}"
PAT="ingest_benchmark.*--model gpt-oss"
PYTHON=".venv310/bin/python3"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

launch() {
  # Key goes in via env, not --api-key: a CLI arg sits in plaintext in `ps`
  # output (any local user, and any log/paste of `ps` output, can read it).
  # src/llm/factory.py falls back to $OPENAI_API_KEY when --api-key is absent.
  OPENAI_API_KEY="$OPENAI_API_KEY_2" nohup "$PYTHON" -m src.evaluations.ingest_benchmark \
    --benchmark longmemeval \
    --dataset benchmark/longmemeval/longmemeval_s_cleaned_core134.json \
    --output-root data/longmemeval/longmemeval_s_cleaned/tag_graph/openai/gpt-oss/four_pass_hierarchical_v2 \
    --provider openai --model gpt-oss \
    --ingestion-mode four-pass --no-json-mode \
    --workers "$WORKERS" \
    --retry-failed-cases-until-complete \
    >> logs/gptoss_nrp_key2.log 2>&1 &
  disown
}

log "monitor starting, polling every ${POLL_SECS}s (key2, single lane, ${WORKERS} workers)"

while true; do
  n=$(pgrep -f "$PAT" 2>/dev/null | wc -l | tr -d ' ')
  if [ "$n" -ge 1 ]; then
    sleep "$POLL_SECS"
    continue
  fi

  log "gpt-oss extraction not running, checking NRP before relaunch"
  if ! curl -s -m 10 https://ellm.nrp-nautilus.io/v1/models >/dev/null 2>&1; then
    log "NRP unreachable, skipping relaunch this cycle"
    sleep "$POLL_SECS"
    continue
  fi

  log "relaunching gpt-oss on key2 (resume skips turns already on disk)"
  launch
  sleep 20
  log "gpt-oss processes now: $(pgrep -f "$PAT" 2>/dev/null | wc -l | tr -d ' ')"
  sleep "$POLL_SECS"
done
