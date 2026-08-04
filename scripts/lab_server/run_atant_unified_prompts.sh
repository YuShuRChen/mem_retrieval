#!/usr/bin/env bash
# Extract all five ATANT splits for the three extraction models on one prompt
# version, and supervise the runs until they finish.
#
# Why a fresh output root: the ATANT corpora already on disk
# (data/atant/<split>/tag_graph/openai/<model>/) carry zero ingestion manifests,
# because they came from the older atant_to_taggraph.py path. Without a manifest
# there is no record of which prompts produced them, which is the same blind
# spot that made the three v2 LongMemEval corpora incomparable. Running through
# ingest_benchmark fixes that: atant_runtime.py writes ingestion_manifest.json
# with prompt_hashes for every case. The output root repeats the assistant hash
# so the provenance survives even if a manifest is lost, and the old corpora
# stay untouched beside it.
#
# ATANT is small. Each story is ~6 user batches with no assistant reply, so
# pass 2 short-circuits on empty assistant_text and never calls the provider.
# 250 stories, 1,563 user turns, roughly 4,700 calls per model against the
# 66,152 turns of LongMemEval core134.
#
# Concurrency: --workers is per authentication slot and ingest_benchmark
# resolves one slot per numbered OPENAI_API_KEY_<N>, so workers=1 over nine keys
# is 9 concurrent per model and 27 across the three. Partitioning keys between
# models was tried and does not work: load_environment_file() setdefaults the
# whole .env back into any variable cleared from the child environment, and
# --api-key would put secrets in ps output. Sharing all nine and dividing by
# workers reaches the same per-key load anyway (3 concurrent requests per key).
#
# The five splits run sequentially inside each model so the per-model figure
# stays at 9 rather than 45.
#
# gpt-oss is included but is expected to be the long pole. NRP serves it as
# gpt-oss-120b at roughly 8 tokens/s: a 2026-08-03 probe on the production path
# measured 129.8s for one 1024-token call at reasoning_effort=medium, and
# timeouts at 145s with the field unset or at "low". It gets --reasoning-effort
# medium, the only setting that returned content at all, and a longer request
# timeout. If it still makes no progress once the other two finish, kill it and
# move gpt-oss to the lab server's 20b.
#
# Usage: nohup bash scripts/lab_server/run_atant_unified_prompts.sh \
#          >> logs/atant_unified.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../.."

# ingest_benchmark.py merges .env into a local copy inside main(), not into
# os.environ, so key_count() below would see nothing without this.
set -a; . ./.env 2>/dev/null; set +a

PROMPT_TAG="66ce8553"          # assistant prompt hash the corpora are built on
WORKERS="${WORKERS:-1}"        # per key; 9 keys -> 9 per model, 27 total
POLL_SECS="${POLL_SECS:-180}"
CORPUS="benchmark/atant/atant-corpus.jsonl"
PYTHON=".venv310/bin/python3"

MODELS_DEFAULT="qwen3-small gemma gpt-oss"
read -r -a MODELS <<< "${MODELS:-$MODELS_DEFAULT}"
SPLITS_DEFAULT="core stress_round_2 stress_round_3 stress_round_4 stress_round_5"
read -r -a SPLITS <<< "${SPLITS:-$SPLITS_DEFAULT}"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

out_root() { echo "data/atant/$2/tag_graph/openai/$1/four_pass_prompts_${PROMPT_TAG}"; }
run_log()  { echo "logs/atant_${1}.log"; }
pat()      { echo "ingest_benchmark.*--benchmark atant.*--model $1 "; }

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

# One model, all five splits in sequence. Runs detached; keys come from .env via
# ingest_benchmark's own loader.
drive_model() {
  local model="$1" split root
  local extra=()
  if [ "$model" = "gpt-oss" ]; then
    # The only reasoning budget that returned content on gpt-oss-120b, plus room
    # for a call that legitimately takes over two minutes.
    extra=(--reasoning-effort medium --request-timeout 300)
  else
    extra=(--request-timeout 145)
  fi
  for split in "${SPLITS[@]}"; do
    root="$(out_root "$model" "$split")"
    mkdir -p "$root"
    log "$model: starting split $split -> $root"
    "$PYTHON" -m src.evaluations.ingest_benchmark \
      --benchmark atant \
      --dataset "$CORPUS" \
      --split "$split" \
      --output-root "$root" \
      --provider openai --model "$model" \
      --ingestion-mode four-pass --no-json-mode \
      --workers "$WORKERS" \
      --retry-failed-cases-until-complete \
      --case-attempts 3 --validation-attempts 3 \
      "${extra[@]}" \
      >> "$(run_log "$model")" 2>&1
    log "$model: split $split exited ($(note_count "$model" "$split") notes)"
  done
  log "$model: all splits done"
}

note_count()    { find "$(out_root "$1" "$2")" -name '*.md' ! -name 'ontology.md' 2>/dev/null | wc -l | tr -d ' '; }
started_cases() { find "$(out_root "$1" "$2")" -name ingestion_manifest.json 2>/dev/null | wc -l | tr -d ' '; }

model_total() {  # notes across all splits for one model
  local model="$1" split total=0
  for split in "${SPLITS[@]}"; do total=$((total + $(note_count "$model" "$split"))); done
  echo "$total"
}

verify_prompt_tag || exit 1

NKEYS=$(key_count)
if [ -z "$NKEYS" ] || [ "$NKEYS" -lt 1 ]; then
  log "FATAL: no API keys resolved"; exit 1
fi
log "$NKEYS keys x $WORKERS workers = $((NKEYS * WORKERS)) concurrent per model, $((NKEYS * WORKERS * ${#MODELS[@]})) total"
log "models: ${MODELS[*]}"
log "splits: ${SPLITS[*]}"

mkdir -p logs
# Two parallel indexed arrays rather than one associative array: macOS ships
# bash 3.2, where `declare -A` does not exist and DRIVER[$m] is parsed as an
# arithmetic index, so a model name like qwen3-small aborts the script under
# set -u.
DRIVER_MODELS=()
DRIVER_PIDS=()
for m in "${MODELS[@]}"; do
  if pgrep -f "$(pat "$m")" >/dev/null 2>&1; then
    log "$m already running, not starting a second driver"
    continue
  fi
  drive_model "$m" &
  DRIVER_MODELS+=("$m")
  DRIVER_PIDS+=("$!")
  log "launched driver for $m (pid $!)"
  sleep 5
done

log "supervising; polling every ${POLL_SECS}s"

while true; do
  sleep "$POLL_SECS"
  alive=0
  i=0
  while [ "$i" -lt "${#DRIVER_MODELS[@]}" ]; do
    m="${DRIVER_MODELS[$i]}"
    pid="${DRIVER_PIDS[$i]}"
    i=$((i + 1))
    if kill -0 "$pid" 2>/dev/null; then
      alive=$((alive + 1))
      log "$m: $(model_total "$m") notes so far"
    fi
  done
  if [ "$alive" -eq 0 ]; then
    log "all drivers finished"
    for m in "${MODELS[@]}"; do
      log "  $m: $(model_total "$m") notes"
      for s in "${SPLITS[@]}"; do
        log "      $s: $(started_cases "$m" "$s")/50 started, $(note_count "$m" "$s") notes"
      done
    done
    exit 0
  fi
done
