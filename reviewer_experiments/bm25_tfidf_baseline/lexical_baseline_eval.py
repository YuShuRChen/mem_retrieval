#!/usr/bin/env python3
"""BM25 / TF-IDF flat lexical baselines, scored on the paper's protocol.

Reviewer requested BM25 in the paper alongside a "complete" (proper,
term-frequency-aware) TF-IDF baseline, as a fair comparison distinct from
retrieval.py's tag_graph_tfidf variant (an IDF-weighted overlap ratio folded
into the ontology graph walk, not a real TF-IDF ranker).

Why this bypasses `src.evaluations.evaluate_benchmark`: that CLI's note
index rejects any case whose haystack lists the same session twice, and 13
of the 500 cases in longmemeval_s_cleaned.json do exactly that (see
adaptive_graph_ablation.py, which hit the same issue for the same reviewer
round). The original pipeline had no such check, so those duplicate
sessions were extracted and scored twice in the runs the paper's Table 1
draws from. Scoring under the new validation would silently change the
conditions and reproduce the ~0.046 MRR drift already diagnosed against
that table. So, like adaptive_graph_ablation.py, this script reuses the
retired offline_eval.py's components directly:

  - longmemeval_loader.py   (zips sessions by index, no dedup)
  - metrics.py              (recall_at_k, mrr)
  - map_notes_to_sessions   (from longmemeval_to_taggraph.py)

and repeats its scoring loop exactly: retrieve at depth 40 over flat note
content (no graph walk), map notes to sessions, de-duplicate preserving
rank order, then recall@1/3/5 over that list with MRR over its full length.

BM25Scorer and TfidfScorer (src/methods/tag_graph/{bm25,tfidf}.py) share
the same tokenizer and both bypass the tag/ontology graph entirely, ranking
raw note content directly. That makes this a fair BM25-vs-TF-IDF comparison
that isolates the ranking function as the only variable.

Usage:
    cd references/evaluations
    ../../.venv310/bin/python3 lexical_baseline_eval.py \
        --corpus ../../data/longmemeval/longmemeval_s_cleaned/tag_graph/openai/gpt-oss/legacy_2026-06_unversioned \
        --dataset ../../benchmark/longmemeval/longmemeval_s_cleaned.json \
        --output-dir ../../eval/results/lexical_baseline_2026-08-04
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

from src.methods.tag_graph.bm25 import BM25Scorer  # noqa: E402
from src.methods.tag_graph.tfidf import TfidfScorer  # noqa: E402

SCORERS = {
    "bm25": BM25Scorer,
    "tfidf": TfidfScorer,
}


def load_notes(case_dir: Path) -> Dict[str, str]:
    notes = {}
    for note_path in sorted(case_dir.glob("*.md")):
        if note_path.name == "ontology.md":
            continue
        notes[note_path.name] = note_path.read_text(encoding="utf-8")
    return notes


def evaluate(case, case_dir: Path, scorer_cls, depth: int, k: int) -> dict:
    notes = load_notes(case_dir)
    scorer = scorer_cls()
    scorer.index(notes)
    ranked_paths = scorer.rank(case.question)[:depth]

    note_to_session = map_notes_to_sessions(case, case_dir)
    seen = set()
    retrieved: List[str] = []
    for path in ranked_paths:
        session_id = note_to_session.get(path)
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
    ap.add_argument("--depth", type=int, default=40, help="Note-level depth before de-dup")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--variants", default=",".join(SCORERS),
                    help="Comma-separated subset of: " + ", ".join(SCORERS))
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

    selected = [v.strip() for v in args.variants.split(",") if v.strip()]
    unknown = set(selected) - set(SCORERS)
    if unknown:
        raise SystemExit(f"Unknown variants: {sorted(unknown)}. Known: {list(SCORERS)}")

    summary = {}
    for name in selected:
        scorer_cls = SCORERS[name]
        rows, failures = [], 0
        started = time.time()
        for i, case in enumerate(cases, 1):
            try:
                rows.append(evaluate(case, corpus / case.question_id, scorer_cls,
                                     args.depth, args.k))
            except Exception as exc:  # noqa: BLE001 - one bad case must not end the sweep
                failures += 1
                print(f"  [{name}] case {case.question_id} failed: "
                      f"{type(exc).__name__}: {str(exc)[:80]}")
            if i % 25 == 0:
                print(f"  [{name}] {i}/{len(cases)} "
                      f"({time.time() - started:.0f}s elapsed)", flush=True)

        csv_path = out_dir / f"lexical_baseline_{name}_{corpus.parent.name}.csv"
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
    print(f"{'variant':16s} {'N':>5s} {'r@1':>7s} {'r@3':>7s} {'r@5':>7s} {'MRR':>7s}")
    print("=" * 74)
    for name in selected:
        s = summary[name]
        print(f"{name:16s} {s['n']:5d} {s['recall_at_1']:7.4f} {s['recall_at_3']:7.4f} "
              f"{s['recall_at_5']:7.4f} {s['mrr']:7.4f}")
        if s["failed"]:
            print(f"{'':16s} {s['failed']} case(s) failed")
    print("=" * 74)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
