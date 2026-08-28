#!/usr/bin/env python3
"""Leave-one-out ablation of AdaptiveGraph on ATANT, the side where locality wins.

Companion to adaptive_graph_ablation.py, which runs the same four configurations
on LongMemEval-S. Together they test whether the benchmark crossover the paper
attributes to diffusion is actually caused by diffusion. The LongMemEval run put
the bulk of AdaptiveGraph's advantage in the TF-IDF file seeding (-0.119 MRR when
removed) rather than in diffusion (-0.020), so the same decomposition is needed
on the side where localized traversal is reported to win.

Scoring follows atant_offline_eval.py exactly, because ATANT ships no gold
session labels: a hit counts when its note content contains the expected
strings, strict meaning all of them and any meaning at least one, with MRR taken
as the reciprocal of the first such rank at depth 40.

Usage:
    cd references/evaluations
    ../../.venv310/bin/python3 atant_adaptive_ablation.py --split core \
        --output-dir ../../artifacts/evaluation_results/ablation
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent.parent
for p in (str(_HERE), str(_REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.methods.adaptive_graph.graph import AdaptiveGraph  # noqa: E402

SPLITS = ("core", "stress_round_2", "stress_round_3", "stress_round_4", "stress_round_5")

CONFIGS: Dict[str, dict] = {
    "full":         {},
    "no_diffusion": {"iterations": 0},
    "no_temporal":  {"temporal_edges": False},
    "no_fileseed":  {"file_seed": False},
    # Interaction probe; see adaptive_graph_ablation.py for the rationale.
    "no_fileseed_no_diffusion": {"file_seed": False, "iterations": 0},
}


def load_stories(corpus_path: Path, split: str) -> List[dict]:
    stories = []
    with open(corpus_path) as fh:
        for line in fh:
            d = json.loads(line)
            if d.get("split") == split:
                stories.append(d)
    return stories


def story_dir_index(notes_root: Path) -> Dict[int, Path]:
    """Map story_id to note directory via the NNN_ filename prefix."""
    idx: Dict[int, Path] = {}
    if not notes_root.is_dir():
        return idx
    for d in notes_root.iterdir():
        if d.is_dir() and d.name[:3].isdigit():
            idx[int(d.name[:3])] = d
    return idx


def first_relevant_rank(hits, expected, mode: str):
    """1-based rank of the first hit whose content matches, else None."""
    exp = [e.lower() for e in expected]
    for i, h in enumerate(hits):
        content = (h.content or "").lower()
        ok = all(e in content for e in exp) if mode == "strict" \
            else any(e in content for e in exp)
        if ok:
            return i + 1
    return None


def run_config(stories, dirs, options: dict, depth: int) -> List[dict]:
    rows = []
    for story in stories:
        sdir = dirs.get(story["story_id"])
        if sdir is None:
            continue
        graph = AdaptiveGraph(storage_dir=sdir, llm=None, retrieval_options=options)
        # The engine builds lazily inside query(); reading tg.engine directly
        # without this leaves the graph empty and every search returns nothing,
        # which scores as a clean zero rather than raising.
        graph._refresh_engine()
        for q in story["questions"]:
            hits = graph.engine.search(q["question"], k=depth)
            row = {
                "story_id": story["story_id"],
                "category": story["category"],
                "question_id": q["question_id"],
                "n_hits": len(hits),
            }
            for mode in ("strict", "any"):
                rank = first_relevant_rank(hits, q["expected_contains"], mode)
                row[f"rank_{mode}"] = rank if rank else ""
                row[f"mrr_{mode}"] = 1.0 / rank if rank else 0.0
                row[f"recall5_{mode}"] = 1.0 if rank and rank <= 5 else 0.0
            rows.append(row)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", default="benchmark/ATANT/atant-corpus.jsonl")
    ap.add_argument("--split", required=True, choices=SPLITS)
    ap.add_argument("--model", default="gpt-oss")
    ap.add_argument("--provider", default="openai")
    ap.add_argument("--depth", type=int, default=40)
    ap.add_argument("--limit", type=int, default=None, help="Max stories")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--configs", default=",".join(CONFIGS))
    args = ap.parse_args()

    corpus_path = (_REPO / args.corpus) if not Path(args.corpus).is_absolute() else Path(args.corpus)
    notes_root = (_REPO / "data" / "atant" / args.split / "tag_graph"
                  / args.provider / args.model)
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    stories = load_stories(corpus_path, args.split)
    if args.limit is not None:
        stories = stories[: args.limit]
    dirs = story_dir_index(notes_root)
    usable = [s for s in stories if s["story_id"] in dirs]
    questions = sum(len(s["questions"]) for s in usable)
    print(f"notes   : {notes_root}")
    print(f"split   : {args.split}, {len(usable)}/{len(stories)} stories on disk, "
          f"{questions} questions")
    print(f"depth   : {args.depth}\n")
    if not usable:
        raise SystemExit("No story directories found; check --split/--model.")

    selected = [c.strip() for c in args.configs.split(",") if c.strip()]
    unknown = set(selected) - set(CONFIGS)
    if unknown:
        raise SystemExit(f"Unknown configs: {sorted(unknown)}. Known: {list(CONFIGS)}")

    summary = {}
    for name in selected:
        started = time.time()
        rows = run_config(usable, dirs, CONFIGS[name], args.depth)
        csv_path = out_dir / f"atant_ablation_{args.split}_{name}_{args.model}.csv"
        with csv_path.open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        n = len(rows)
        summary[name] = {
            "n": n,
            "seconds": time.time() - started,
            **{m: sum(r[m] for r in rows) / n
               for m in ("mrr_strict", "mrr_any", "recall5_strict")},
        }
        print(f"  [{name}] {n} questions in {summary[name]['seconds']:.0f}s "
              f"-> {csv_path.name}")

    print("\n" + "=" * 78)
    print(f"{'config':16s} {'N':>5s} {'MRR strict':>11s} {'MRR any':>9s} "
          f"{'r@5 strict':>11s}  vs full")
    print("=" * 78)
    base = summary.get("full", {}).get("mrr_strict")
    for name in selected:
        s = summary[name]
        delta = "" if base is None or name == "full" else f"  {s['mrr_strict'] - base:+.4f}"
        print(f"{name:16s} {s['n']:5d} {s['mrr_strict']:11.4f} {s['mrr_any']:9.4f} "
              f"{s['recall5_strict']:11.4f}{delta}")
    print("=" * 78)
    print("\nNegative delta = removing that component hurts, so it was contributing.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
