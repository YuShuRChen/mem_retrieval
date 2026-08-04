#!/usr/bin/env bash
# Show ATANT extraction progress: per model, per split, plus a rate and ETA.
#
# Usage: bash scripts/lab_server/atant_progress.sh
#        watch -n 60 bash scripts/lab_server/atant_progress.sh   # if watch is installed
#
# Note counts come from the .md files on disk rather than the logs, because a
# note is written as soon as its turn finishes while the log only prints when a
# whole case completes. Each ATANT story is one user turn per note, so the
# per-split targets below are the batch counts in the corpus.
set -uo pipefail
cd "$(dirname "$0")/../.."

PROMPT_TAG="${PROMPT_TAG:-66ce8553}"
MODELS="${MODELS:-qwen3-small gemma gpt-oss}"
SPLITS="${SPLITS:-core stress_round_2 stress_round_3 stress_round_4 stress_round_5}"

# Expected notes per split (one per user batch in atant-corpus.jsonl).
target_for() {
  case "$1" in
    core)           echo 394 ;;
    stress_round_2) echo 343 ;;
    stress_round_3) echo 316 ;;
    stress_round_4) echo 261 ;;
    stress_round_5) echo 249 ;;
    *)              echo 0 ;;
  esac
}
TOTAL_TARGET=1563

root_for() { echo "data/atant/$2/tag_graph/openai/$1/four_pass_prompts_${PROMPT_TAG}"; }
count_notes() { find "$1" -name '*.md' ! -name 'ontology.md' 2>/dev/null | wc -l | tr -d ' '; }
count_cases() { find "$1" -name ingestion_manifest.json 2>/dev/null | wc -l | tr -d ' '; }

echo "=== ATANT extraction, prompt $PROMPT_TAG, $(date '+%Y-%m-%d %H:%M:%S') ==="

running=$(pgrep -f "ingest_benchmark.*--benchmark atant" 2>/dev/null | wc -l | tr -d ' ')
if [ "$running" -eq 0 ]; then
  echo "no extraction process running"
else
  echo "$running extraction process(es) running:"
  pgrep -f "ingest_benchmark.*--benchmark atant" | while read -r pid; do
    ps -o command= -p "$pid" \
      | sed -E 's/.*--split ([^ ]+).*--model ([^ ]+).*/    \2 -> \1/'
  done
fi
echo

for m in $MODELS; do
  total=0
  line=""
  for s in $SPLITS; do
    root="$(root_for "$m" "$s")"
    n=$(count_notes "$root")
    c=$(count_cases "$root")
    t=$(target_for "$s")
    total=$((total + n))
    if [ "$n" -eq 0 ]; then
      mark="  ."
    elif [ "$n" -ge "$t" ]; then
      mark="ok"
    else
      mark="$((n * 100 / t))%"
    fi
    line="$line  ${s#stress_round_}:${c}案/${n}n/${mark}"
  done
  pct=$((total * 100 / TOTAL_TARGET))
  # Notes written in the last 10 minutes, as a live rate.
  recent=0
  now=$(date +%s)
  for s in $SPLITS; do
    root="$(root_for "$m" "$s")"
    [ -d "$root" ] || continue
    r=$(find "$root" -name '*.md' ! -name 'ontology.md' -exec stat -f '%m' {} + 2>/dev/null \
        | awk -v t=$((now - 600)) '$1>t' | wc -l | tr -d ' ')
    recent=$((recent + r))
  done
  eta=""
  if [ "$recent" -gt 0 ] && [ "$total" -lt "$TOTAL_TARGET" ]; then
    eta=" · $((recent / 10)) notes/min · 剩約 $(( (TOTAL_TARGET - total) * 10 / recent )) 分鐘"
  elif [ "$total" -ge "$TOTAL_TARGET" ]; then
    eta=" · 完成"
  fi
  printf '%-12s %5d/%d (%d%%)%s\n' "$m" "$total" "$TOTAL_TARGET" "$pct" "$eta"
  echo "            $line"
done

echo
echo "=== supervisor 最近事件 ==="
grep -E "starting split|exited|finished|FATAL" logs/atant_unified.log 2>/dev/null | tail -6
