#!/usr/bin/env python3
"""Leave-one-out ablation of AdaptiveGraph, on the corpus the paper reports.

Reviewer nMMu objected that AdaptiveGraph is not Personalized PageRank
substituted for breadth-first search: it also adds chronological edges between
conversation files and seeds relevance from ontology-tag matches plus direct
TF-IDF on file nodes. A win therefore cannot be attributed to diffusion, which
is the paper's headline claim. This runs the full method and three one-component
removals so each contribution can be read off separately.

Why this exists rather than `src.evaluations.evaluate_benchmark --method-option`:
that CLI works, but its note index rejects any case whose haystack lists the same
session twice, and 13 of the 500 cases in longmemeval_s_cleaned.json do exactly
that (3 of 134 in core134). The original pipeline had no such check, so those
duplicate sessions were extracted and scored twice in the runs the paper reports.
Running the ablation under the new validation would silently change the
conditions. The instruction was to reproduce the original setup untouched, so
this script reuses the original components directly:

  - references/evaluations/longmemeval_loader.py  (zips sessions by index, no dedup)
  - references/evaluations/metrics.py             (recall_at_k, mrr)
  - map_notes_to_sessions from longmemeval_to_taggraph.py, byte-identical to the
    copy in the retired offline_eval.py apart from a type annotation

and repeats the scoring loop of the retired offline_eval.py exactly: retrieve at
depth 40, map notes to sessions, de-duplicate preserving rank order, then take
recall@1/3/5 over that list with MRR over its full length rather than a slice.

Absolute numbers will not match the teammate grid the paper's tables draw from;
that grid uses a different scoring protocol, measured about 0.046 MRR apart on
six paired variant/model runs. The ablation answers an internal question, so what
matters is that all four configurations are scored identically on identical data.

Usage:
    cd references/evaluations
    ../../.venv310/bin/python3 adaptive_graph_ablation.py \
        --corpus ../../data/longmemeval/longmemeval_s_cleaned/tag_graph/openai/gpt-oss/legacy_2026-06_unversioned \
        --dataset ../../benchmark/longmemeval/longmemeval_s_cleaned.json \
        --output-dir ../../artifacts/evaluation_results/ablation
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Dict, List

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent.parent
for p in (str(_HERE), str(_REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)

from longmemeval_loader import load_dataset  # noqa: E402
from longmemeval_to_taggraph import map_notes_to_sessions  # noqa: E402
from metrics import mrr, recall_at_k  # noqa: E402

from src.methods.adaptive_graph.graph import AdaptiveGraph  # noqa: E402

# Full method first so a shared regression shows up immediately; each of the
# others removes exactly one component from it.
CONFIGS: Dict[str, dict] = {
    "full":          {},
    "no_diffusion":  {"iterations": 0},
    "no_temporal":   {"temporal_edges": False},
    "no_fileseed":   {"file_seed": False},
    # Interaction probe: diffusion and file seeding may be redundant paths to the
    # same files, which one-at-a-time removal cannot distinguish. Pairing this
    # with no_fileseed gives diffusion's contribution when the lexical seed is
    # absent, against its contribution when the seed is present (full vs
    # no_diffusion).
    "no_fileseed_no_diffusion": {"file_seed": False, "iterations": 0},
}


def evaluate(case, case_dir: Path, options: dict, depth: int, k: int) -> dict:
    graph = AdaptiveGraph(storage_dir=case_dir, llm=None, retrieval_options=options)
    # Without this the knowledge graph stays empty and every query returns
    # nothing, which reads as a uniform score of 0 rather than as an error.
    # AdaptiveGraphRetriever does the same after constructing the graph.
    graph._refresh_engine()
    note_to_session = map_notes_to_sessions(case, case_dir)
    hits = graph.engine.search(case.question, k=max(depth, k))

    seen = set()
    retrieved: List[str] = []
    for hit in hits:
        session_id = note_to_session.get(Path(hit.path).name)
        if session_id and session_id not in seen:
            retrieved.append(session_id)
            seen.add(session_id)

    gold = case.answer_session_ids
    return {
        "question_id": case.question_id,
        "question_type": case.question_type,
        "recall_at_1": recall_at_k(retrieved, gold, k=1),
        "recall_at_3": recall_at_k(retrieved, gold, k=3),
        "recall_at_5": recall_at_k(retrieved, gold, k=5),
        "mrr": mrr(retrieved, gold),
        "n_sessions_retrieved": len(retrieved),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True, help="Directory of pre-extracted case dirs")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--depth", type=int, default=40, help="File-level depth before de-dup")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--configs", default=",".join(CONFIGS),
                    help="Comma-separated subset of: " + ", ".join(CONFIGS))
    args = ap.parse_args()

    corpus = Path(args.corpus).resolve()
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    cases = load_dataset(args.dataset)
    if args.limit is not None:
        cases = cases[: args.limit]
    cases = [c for c in cases if (corpus / c.question_id).is_dir()]
    print(f"corpus  : {corpus}")
    print(f"cases   : {len(cases)} with a directory on disk")
    print(f"depth   : {args.depth}, k={args.k}\n")

    selected = [c.strip() for c in args.configs.split(",") if c.strip()]
    unknown = set(selected) - set(CONFIGS)
    if unknown:
        raise SystemExit(f"Unknown configs: {sorted(unknown)}. Known: {list(CONFIGS)}")

    summary = {}
    for name in selected:
        options = CONFIGS[name]
        rows, failures = [], 0
        started = time.time()
        for i, case in enumerate(cases, 1):
            try:
                rows.append(evaluate(case, corpus / case.question_id, options,
                                     args.depth, args.k))
            except Exception as exc:  # noqa: BLE001 - one bad case must not end the sweep
                failures += 1
                print(f"  [{name}] case {case.question_id} failed: "
                      f"{type(exc).__name__}: {str(exc)[:80]}")
            if i % 25 == 0:
                print(f"  [{name}] {i}/{len(cases)} "
                      f"({time.time() - started:.0f}s elapsed)", flush=True)

        csv_path = out_dir / f"adaptive_ablation_{name}_{corpus.parent.name}.csv"
        with csv_path.open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

        n = len(rows)
        summary[name] = {
            "n": n,
            "failed": failures,
            "seconds": time.time() - started,
            **{m: sum(r[m] for r in rows) / n for m in
               ("recall_at_1", "recall_at_3", "recall_at_5", "mrr")},
        }
        print(f"  [{name}] done in {summary[name]['seconds']:.0f}s -> {csv_path.name}\n")

    print("=" * 74)
    print(f"{'config':16s} {'N':>5s} {'r@1':>7s} {'r@3':>7s} {'r@5':>7s} {'MRR':>7s}  vs full")
    print("=" * 74)
    base = summary.get("full", {}).get("mrr")
    for name in selected:
        s = summary[name]
        delta = "" if base is None or name == "full" else f"  {s['mrr'] - base:+.4f}"
        print(f"{name:16s} {s['n']:5d} {s['recall_at_1']:7.4f} {s['recall_at_3']:7.4f} "
              f"{s['recall_at_5']:7.4f} {s['mrr']:7.4f}{delta}")
        if s["failed"]:
            print(f"{'':16s} {s['failed']} case(s) failed")
    print("=" * 74)
    print("\nNegative delta = removing that component hurts, so it was contributing.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
