#!/usr/bin/env bash
# Re-extract core134 for all three extraction models on one prompt version, and
# supervise the three runs until they finish.
#
# Why this exists: the previous v2 corpora sat on three different prompt
# versions (gemma 07-21, gpt-oss 07-31, qwen3-small 08-01) because
# ingestion/prompts.py kept changing under them. The 08-01 commit, labelled
# "minor improvements", rewrote ASSISTANT_CONCEPT_PROMPT from exhaustive atomic
# extraction to a compact form capped at 12 concepts, which is exactly the
# dimension the paper's single-session-assistant claim rests on. Comparing
# extraction models across those corpora would have measured the prompt change
# rather than the model. All three are backed up under
# four_pass_hierarchical_v2_prompts_<commit>_20260802/ and rebuilt here on the
# post-merge prompts.
#
# Output roots carry the assistant prompt hash so this cannot happen silently
# again. PROMPT_TAG is checked against the running code before every launch and
# the script refuses to start, or to relaunch mid-run, if it drifts.
#
# Concurrency, and why --workers is 1:
#
# --workers is per authentication slot, and ingest_benchmark.py resolves those
# slots from every numbered OPENAI_API_KEY_<N>, so the effective figure is
# workers x keys. .env currently holds nine numbered keys, giving 9 concurrent
# requests per model and 27 across the three. That sits under the load NRP has
# been shown to tolerate: 2026-07-24 saw 32 concurrent overload it, and
# 2026-08-01 ran 92 (72 + 4 + 16) with throughput collapsing to 0.5-5.9
# notes/min as workers spent their time in 60s/120s backoff.
#
# An earlier version of this script tried to give each model its own three keys
# via `env -u`, aiming for 4 workers x 3 keys each. That does not work.
# ingest_benchmark.py calls load_environment_file(REPOSITORY_ROOT / ".env") and
# fills in anything not already exported, so the keys cleared from the child
# environment came straight back from the file and each model resolved ten slots
# instead of three, launching 40 workers apiece for 120 in total. Partitioning
# would require --api-key, which puts secrets in `ps` output. Sharing all nine
# keys and dividing by workers instead reaches the same total safely: each key
# carries three concurrent requests, one per model.
#
# Flags are identical across the three models on purpose. --no-json-mode is
# applied uniformly: gpt-oss needed it in earlier runs, and varying a provider
# flag between models would be one more difference in a comparison meant to
# isolate the model.
#
# Usage: nohup bash scripts/lab_server/run_core134_unified_prompts.sh \
#          >> logs/core134_unified.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../.."

# ingest_benchmark.py merges .env into a local copy inside main(), not into
# os.environ, so key_count() below would see nothing without this.
set -a; . ./.env 2>/dev/null; set +a

PROMPT_TAG="66ce8553"          # assistant prompt hash the corpora are built on
WORKERS="${WORKERS:-1}"        # per key; 9 keys -> 9 per model, 27 total
POLL_SECS="${POLL_SECS:-180}"
DATASET="benchmark/longmemeval/longmemeval_s_cleaned_core134.json"
PYTHON=".venv310/bin/python3"

# Override to run a subset, e.g. MODELS="qwen3-small gemma" to leave gpt-oss out.
# gpt-oss is excluded by default as of 2026-08-03: NRP serves it as
# openai/gpt-oss-120b, which spends its entire output budget on reasoning tokens
# and returns content=null. A trivial 10-token request took 32.9s, so every
# extraction call exhausted --request-timeout and the run sat in 60s backoff
# producing 1 note in 15 minutes. The old longmemeval_to_taggraph.py passed
# --reasoning-effort medium to hold that down; ingest_benchmark.py has no such
# flag and src/llm/openai.py never sends the field, so the model cannot be
# driven usefully until that is restored.
MODELS_DEFAULT="qwen3-small gemma"
read -r -a MODELS <<< "${MODELS:-$MODELS_DEFAULT}"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

out_root() { echo "data/longmemeval/longmemeval_s_cleaned/tag_graph/openai/$1/four_pass_hierarchical_v2_prompts_${PROMPT_TAG}"; }
run_log()  { echo "logs/core134_${1}.log"; }
pat()      { echo "ingest_benchmark.*--model $1 "; }

# Refuse to run if the code's prompts are not the ones the output roots claim.
verify_prompt_tag() {
  local actual
  actual=$($PYTHON -c "
from src.evaluations.ingestion.manifest import extraction_prompt_hashes
print(extraction_prompt_hashes()['assistant'])" 2>/dev/null)
  if [ -z "$actual" ]; then
    log "FATAL: could not read prompt hashes"; return 1
  fi
  if [ "${actual:0:8}" != "$PROMPT_TAG" ]; then
    log "FATAL: assistant prompt is ${actual:0:8}, expected $PROMPT_TAG."
    log "       prompts.py changed; update PROMPT_TAG and use a fresh output root."
    return 1
  fi
  log "prompt check ok (assistant ${actual:0:8})"
}

key_count() {
  $PYTHON -c "
from src.evaluations.ingest_benchmark import environment_api_keys
print(len(environment_api_keys('openai')))" 2>/dev/null
}

launch() {  # $1=model. Keys come from .env via ingest_benchmark's own loader.
  local model="$1"
  nohup "$PYTHON" -m src.evaluations.ingest_benchmark \
    --benchmark longmemeval \
    --dataset "$DATASET" \
    --output-root "$(out_root "$model")" \
    --provider openai --model "$model" \
    --ingestion-mode four-pass --no-json-mode \
    --workers "$WORKERS" \
    --retry-failed-cases-until-complete \
    --case-attempts 3 --validation-attempts 3 --request-timeout 145 \
    >> "$(run_log "$model")" 2>&1 &
  disown
}

finished() { grep -q "Ingestion successfully completed" "$(run_log "$1")" 2>/dev/null; }
started_cases() { find "$(out_root "$1")" -name ingestion_manifest.json 2>/dev/null | wc -l | tr -d ' '; }
note_count()    { find "$(out_root "$1")" -name '*.md' ! -name 'ontology.md' 2>/dev/null | wc -l | tr -d ' '; }

verify_prompt_tag || exit 1

NKEYS=$(key_count)
if [ -z "$NKEYS" ] || [ "$NKEYS" -lt 1 ]; then
  log "FATAL: no API keys resolved"; exit 1
fi
log "$NKEYS keys x $WORKERS workers = $((NKEYS * WORKERS)) concurrent per model, $((NKEYS * WORKERS * ${#MODELS[@]})) total"

mkdir -p logs
for m in "${MODELS[@]}"; do
  mkdir -p "$(out_root "$m")"
  if pgrep -f "$(pat "$m")" >/dev/null 2>&1; then
    log "$m already running, adopting"
  else
    launch "$m"
    log "launched $m -> $(out_root "$m")"
  fi
  sleep 5
done

log "supervising; polling every ${POLL_SECS}s"

while true; do
  sleep "$POLL_SECS"
  all_done=1
  for m in "${MODELS[@]}"; do
    if pgrep -f "$(pat "$m")" >/dev/null 2>&1; then
      all_done=0
      continue
    fi
    finished "$m" && continue
    all_done=0
    log "$m died at $(started_cases "$m")/134 started, $(note_count "$m") notes; checking NRP"
    if ! curl -s -m 10 https://ellm.nrp-nautilus.io/v1/models >/dev/null 2>&1; then
      log "NRP unreachable, retrying next cycle"
      continue
    fi
    verify_prompt_tag || { log "FATAL: prompts drifted mid-run, not relaunching $m"; exit 1; }
    launch "$m"
    log "relaunched $m (cases with a manifest resume, the rest start fresh)"
  done
  if [ "$all_done" -eq 1 ]; then
    log "all three models finished"
    for m in "${MODELS[@]}"; do log "  $m: $(started_cases "$m")/134 started, $(note_count "$m") notes"; done
    exit 0
  fi
done
