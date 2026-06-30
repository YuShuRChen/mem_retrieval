"""Emit {question_id: {note_filename: session_id}} for a pre-extracted note tree.

Reuses offline_eval.map_notes_to_sessions so the openclaw notes-bench scores
against the exact same note->session mapping that TagGraph's offline_eval uses.
"""
import sys
import json
import argparse
from pathlib import Path
from typing import Dict, List

_HERE = Path(__file__).resolve().parent
for _p in (str(_HERE.parent.parent), str(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from offline_eval import map_notes_to_sessions
from longmemeval_loader import load_dataset


def build_mapping(cases: List, preextracted_root: Path) -> Dict[str, Dict[str, str]]:
    out: Dict[str, Dict[str, str]] = {}
    for case in cases:
        case_dir = preextracted_root / case.question_id
        if not case_dir.is_dir():
            continue
        out[case.question_id] = map_notes_to_sessions(case, case_dir)
    return out


def main():
    ap = argparse.ArgumentParser(description="Emit note->session mapping JSON.")
    ap.add_argument("--dataset", required=True, help="LongMemEval dataset JSON")
    ap.add_argument("--preextracted-dir", required=True,
                    help="Note tree, e.g. data/longmemeval/longmemeval_s_cleaned/tag_graph/openai/gpt-oss")
    ap.add_argument("--output", required=True, help="Mapping JSON output path")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    cases = load_dataset(Path(args.dataset))
    if args.limit:
        cases = cases[:args.limit]
    mapping = build_mapping(cases, Path(args.preextracted_dir))

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(mapping, ensure_ascii=False), encoding="utf-8")
    n_notes = sum(len(v) for v in mapping.values())
    print(f"Wrote mapping for {len(mapping)} cases, {n_notes} notes -> {out_path}")


if __name__ == "__main__":
    main()
