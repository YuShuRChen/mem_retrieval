#!/usr/bin/env python3
"""Does diffusion's contribution depend on distractor density? Measured inside one dataset.

Reviewer SpWG's objection: the paper infers topic dilution from a crossover between
LongMemEval and ATANT, but those benchmarks differ in task construction, question
distribution, relevance annotation, and evaluation criteria. LongMemEval uses gold session
labels while ATANT matches answer substrings, so the two do not even agree on what counts
as a hit, and a cross-benchmark crossover cannot isolate memory structure as the cause. The
remedy asked for was to vary memory size, topic diversity, distractor density, or graph
connectivity within a controlled dataset.

This varies distractor density and holds everything else fixed: same corpus, same notes,
same ontology, same questions, same metric, same scoring loop.

Design notes:

- Gold sessions are always kept. Dropping them would make a case unanswerable and recall
  would go to zero for reasons that have nothing to do with retrieval.
- The level is therefore the count of *distractor* sessions, not the total. Fixing the total
  instead would force cases with more gold sessions than the level to be dropped, and the
  case set would differ between levels. Gold counts run 1 to 6 here, so a total of 2 would
  lose 74 of the 500 cases. Counting distractors keeps all 500 at every level.
- Subsetting is done by symlinking the chosen notes into a temporary directory, so no
  re-extraction is involved and the note contents are byte-identical across levels.
- The ontology is held at the full-corpus version rather than re-derived per subset, because
  re-deriving it would mean re-running extraction. Only one thing changes between levels.

Usage:
    cd references/evaluations
    ../../.venv310/bin/python3 subsample_dilution.py \
        --corpus ../../data/longmemeval/longmemeval_s_cleaned/tag_graph/openai/gpt-oss/legacy_2026-06_unversioned \
        --dataset ../../benchmark/longmemeval/longmemeval_s_cleaned.json \
        --output-dir ../../artifacts/evaluation_results/ablation
"""
from __future__ import annotations

import argparse
import csv
import random
import shutil
import sys
import tempfile
import time
from collections import defaultdict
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

CONFIGS = {"full": {}, "no_diffusion": {"iterations": 0}}
# With the lexical file seed present, diffusion and file seeding are redundant
# paths to the same files, so diffusion's marginal contribution is suppressed at
# every density. These configs remove the seed, which is the condition where a
# density effect can show.
CONFIGS_NOSEED = {"full": {"file_seed": False},
                  "no_diffusion": {"file_seed": False, "iterations": 0}}


def build_subset_dir(case_dir: Path, keep_notes: set[str], workdir: Path) -> Path:
    """Symlink the chosen notes plus the ontology into a fresh directory."""
    sub = workdir / case_dir.name
    sub.mkdir(parents=True, exist_ok=True)
    ontology = case_dir / "ontology.md"
    if ontology.exists():
        (sub / "ontology.md").symlink_to(ontology.resolve())
    for name in keep_notes:
        src = case_dir / name
        if src.exists():
            (sub / name).symlink_to(src.resolve())
    return sub


def evaluate(case, case_dir: Path, note_to_session: Dict[str, str],
             keep_sessions: set[str], options: dict, workdir: Path,
             depth: int, k: int) -> dict:
    keep_notes = {n for n, s in note_to_session.items() if s in keep_sessions}
    sub = build_subset_dir(case_dir, keep_notes, workdir)
    try:
        graph = AdaptiveGraph(storage_dir=sub, llm=None, retrieval_options=options)
        graph._refresh_engine()
        hits = graph.engine.search(case.question, k=max(depth, k))
        seen, retrieved = set(), []
        for hit in hits:
            sid = note_to_session.get(Path(hit.path).name)
            if sid and sid not in seen:
                retrieved.append(sid)
                seen.add(sid)
        gold = case.answer_session_ids
        return {
            "question_id": case.question_id,
            "question_type": case.question_type,
            "n_sessions_in_store": len(keep_sessions),
            "n_notes_in_store": len(keep_notes),
            "recall_at_1": recall_at_k(retrieved, gold, k=1),
            "recall_at_3": recall_at_k(retrieved, gold, k=3),
            "recall_at_5": recall_at_k(retrieved, gold, k=5),
            "mrr": mrr(retrieved, gold),
        }
    finally:
        shutil.rmtree(sub, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--distractors", default="0,3,8,18,36",
                    help="Distractor counts to sweep; gold sessions are always kept")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--depth", type=int, default=40)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-file-seed", action="store_true",
                    help="Sweep with the lexical file seed disabled")
    args = ap.parse_args()
    configs = CONFIGS_NOSEED if args.no_file_seed else CONFIGS
    tag = "_noseed" if args.no_file_seed else ""

    corpus = Path(args.corpus).resolve()
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    levels = [int(x) for x in args.distractors.split(",") if x.strip()]

    cases = load_dataset(args.dataset)
    if args.limit is not None:
        cases = cases[: args.limit]
    cases = [c for c in cases if (corpus / c.question_id).is_dir()]
    print(f"corpus     : {corpus}")
    print(f"cases      : {len(cases)}")
    print(f"distractors: {levels}  (gold sessions always retained)")
    print(f"seed       : {args.seed}\n")

    # Precompute the note->session map once per case; it depends on the full case
    # ordering, which is how the notes were numbered when they were written.
    mappings, session_sets = {}, {}
    for case in cases:
        m = map_notes_to_sessions(case, corpus / case.question_id)
        mappings[case.question_id] = m
        by_session = defaultdict(set)
        for note, sid in m.items():
            by_session[sid].add(note)
        session_sets[case.question_id] = by_session

    summary = {}
    workroot = Path(tempfile.mkdtemp(prefix="subsample_"))
    try:
        for level in levels:
            for name, options in configs.items():
                rng = random.Random(args.seed)  # same draw for both configs at a level
                rows, started = [], time.time()
                for case in cases:
                    gold = set(case.answer_session_ids)
                    available = set(session_sets[case.question_id]) - gold
                    n = min(level, len(available))
                    keep = gold | set(rng.sample(sorted(available), n))
                    rows.append(evaluate(case, corpus / case.question_id,
                                         mappings[case.question_id], keep, options,
                                         workroot, args.depth, args.k))
                csv_path = out_dir / f"subsample_d{level}_{name}{tag}_{corpus.parent.name}.csv"
                with csv_path.open("w", newline="") as fh:
                    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                    w.writeheader()
                    w.writerows(rows)
                n = len(rows)
                summary[(level, name)] = {
                    "mrr": sum(r["mrr"] for r in rows) / n,
                    "r5": sum(r["recall_at_5"] for r in rows) / n,
                    "notes": sum(r["n_notes_in_store"] for r in rows) / n,
                    "sessions": sum(r["n_sessions_in_store"] for r in rows) / n,
                }
                print(f"  d={level:<3d} {name:14s} MRR={summary[(level, name)]['mrr']:.4f} "
                      f"({time.time() - started:.0f}s)", flush=True)
    finally:
        shutil.rmtree(workroot, ignore_errors=True)

    print("\n" + "=" * 84)
    print(f"{'distractors':>11s} {'sessions':>9s} {'notes':>8s} {'full MRR':>9s} "
          f"{'no_diff MRR':>12s} {'diffusion contributes':>22s}")
    print("=" * 84)
    for level in levels:
        f, nd = summary[(level, "full")], summary[(level, "no_diffusion")]
        print(f"{level:11d} {f['sessions']:9.1f} {f['notes']:8.1f} {f['mrr']:9.4f} "
              f"{nd['mrr']:12.4f} {f['mrr'] - nd['mrr']:+22.4f}")
    print("=" * 84)
    print("\nPositive in the last column = diffusion is helping at that distractor density.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
