"""Quick post-run diagnostic — answers two questions:

  1. Did the LLM actually produce useful 5W extractions?
     (or did everything fall back to #what/general / n/a?)
  2. Did the resulting .md files end up in the notes/ directory?

Usage:
    python -m eval.inspect_5w eval/results/traces/q15b_graph
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path


def inspect(trace_root: Path) -> int:
    case_dirs = sorted([d for d in trace_root.iterdir() if d.is_dir()])
    if not case_dirs:
        print(f"no case dirs under {trace_root}")
        return 1

    print(f"\n=== inspecting {len(case_dirs)} cases under {trace_root} ===\n")

    total_chunks = 0
    parse_failed = 0
    fallback_count = 0
    valid_5w = 0
    md_count_total = 0
    what_tag_counter: Counter[str] = Counter()

    for case_dir in case_dirs:
        trace_path = case_dir / "trace.json"
        notes_dir = case_dir / "notes"
        md_files = list(notes_dir.glob("*.md")) if notes_dir.exists() else []
        md_count_total += len(md_files)

        if not trace_path.exists():
            print(f"[{case_dir.name}] no trace.json")
            continue

        t = json.loads(trace_path.read_text(encoding="utf-8"))
        ingested = t.get("ingested", [])
        retrieved = t.get("retrieved", [])
        gold = t.get("gold", "")
        predicted = t.get("answer_raw", "")

        case_what: list[str] = []
        case_parse_fail = 0
        case_fallback = 0
        for ev in ingested:
            total_chunks += 1
            raw = ev.get("extraction_raw") or ""
            five = ev.get("extracted_5w") or {}
            what = five.get("what") or []
            # crude JSON-fail detector: raw doesn't contain valid JSON braces
            try:
                json.loads(raw)
            except Exception:
                case_parse_fail += 1
                parse_failed += 1
            # fallback fingerprint from llm_client._fallback_5w
            if what == ["#what/general"] and (five.get("when") == ["n/a"]) and (five.get("where") == ["n/a"]):
                case_fallback += 1
                fallback_count += 1
            else:
                valid_5w += 1
            case_what.extend(what)
            what_tag_counter.update(what)

        unique_what = sorted(set(case_what))
        print(f"[{case_dir.name}] chunks={len(ingested)} "
              f"json-fail={case_parse_fail} fallback={case_fallback} "
              f".md_files={len(md_files)} retrieved={len(retrieved)}")
        print(f"   gold='{gold[:60]}'  predicted='{predicted[:60]}'")
        print(f"   unique #what tags ({len(unique_what)}): {unique_what[:8]}{'...' if len(unique_what)>8 else ''}")

    n = max(total_chunks, 1)
    print("\n=== summary ===")
    print(f"total ingested chunks      : {total_chunks}")
    print(f"  JSON parse failures      : {parse_failed}  ({parse_failed/n:.1%})")
    print(f"  fallback (generic) 5W    : {fallback_count}  ({fallback_count/n:.1%})")
    print(f"  apparently-valid 5W      : {valid_5w}  ({valid_5w/n:.1%})")
    print(f"total .md files on disk    : {md_count_total}")
    print(f"top-10 #what tags overall  : {what_tag_counter.most_common(10)}")
    print()

    # verdict
    if total_chunks == 0:
        print("VERDICT: nothing was ingested — extraction may have crashed.")
    elif fallback_count / n > 0.5:
        print("VERDICT: >50% chunks hit the fallback 5W. The LLM is likely failing")
        print("         to produce parseable / useful structured output.")
        print("         5W is NOT effectively functioning end-to-end.")
    elif valid_5w / n > 0.7 and len(what_tag_counter) >= max(3, total_chunks // 3):
        print("VERDICT: 5W extraction is producing diverse, structured tags.")
        print("         The pipeline is working as designed.")
    else:
        print("VERDICT: extraction runs but tag diversity is low — graph likely")
        print("         collapses everything into a few topics. Inspect the .md")
        print("         files directly to confirm.")
    return 0


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: python -m eval.inspect_5w <trace_dir>")
        return 2
    return inspect(Path(sys.argv[1]))


if __name__ == "__main__":
    raise SystemExit(main())
