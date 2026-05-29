"""Temporal-decay sweep, unified for openclaw + tag_graph.

For each LongMemEval case:
  1. Ingest all sessions once with date = today (and warm the backend with one
     throwaway query so e.g. openclaw's embedding cache is filled — keeps
     scores stable across offsets).
  2. For each offset in OFFSETS_DAYS, mutate the answer-session record dates
     to (today - offset), re-query, and compute recall@k / MRR.

Each backend reports its own theoretical temporal weight column:
  - openclaw  : 0.5 ** (offset / 30)  (30-day half-life, HybridConfig default)
  - tag_graph : 1 / (1 + 0.1·ln(1+offset))  (gentle log decay, ranking-only)

Usage:
    python -m references.eval.temporal_sweep --dataset DATA.json \\
        --backend openclaw --limit 10 \\
        --output references/eval/results/temporal_openclaw.csv

    python -m references.eval.temporal_sweep --dataset DATA.json \\
        --backend tag_graph --llm dummy --limit 10 \\
        --output references/eval/results/temporal_taggraph.csv
"""
from __future__ import annotations

import argparse
import csv
import statistics
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List

_HERE = Path(__file__).resolve().parent
_SVC = _HERE.parent.parent  # repo root (so 'src.' imports resolve)
if str(_SVC) not in sys.path:
    sys.path.insert(0, str(_SVC))

from src.evaluations.longmemeval_loader import load_dataset
from src.evaluations.metrics import mrr, recall_at_k
from src.evaluations._backend import make_backend


OFFSETS_DAYS = [0, 10, 30, 60, 90, 180, 365]


def per_case_sweep(case, backend, today: date, k: int = 5) -> Dict[int, Dict[str, float]]:
    """Run one case through every offset. Returns {offset: {metric: value}}."""
    store = backend.new_store()

    answer_record_idxs: List[int] = []
    for s in case.sessions:
        body = s.as_text()
        if not body.strip():
            continue
        backend.add(store, body, source_id=s.session_id, date=today)
        rec_idx = backend.n_records(store) - 1
        if s.session_id in case.answer_session_ids:
            answer_record_idxs.append(rec_idx)

    if not answer_record_idxs:
        return {}

    # Warm pass: stabilizes openclaw's lazy embeddings; cheap no-op for tag_graph.
    _ = backend.query(store, case.question, k=k)

    out: Dict[int, Dict[str, float]] = {}
    for offset in OFFSETS_DAYS:
        target = today - timedelta(days=offset)
        for idx in answer_record_idxs:
            backend.set_record_date(store, idx, target)

        retrieved = backend.query(store, case.question, k=k)
        out[offset] = {
            "recall_at_1": recall_at_k(retrieved, case.answer_session_ids, 1),
            "recall_at_3": recall_at_k(retrieved, case.answer_session_ids, 3),
            "recall_at_5": recall_at_k(retrieved, case.answer_session_ids, 5),
            "mrr": mrr(retrieved, case.answer_session_ids),
        }
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True)
    p.add_argument("--backend", default="openclaw", choices=["openclaw", "tag_graph"])
    p.add_argument("--llm", default="dummy", help="5W tagger (tag_graph only)")
    p.add_argument("--limit", type=int, default=10)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--output", required=True)
    p.add_argument("--per-case-output", default=None)
    args = p.parse_args(argv)

    backend = make_backend(args.backend, llm=args.llm)
    cases = load_dataset(args.dataset)[: args.limit]
    today = date.today()

    suffix = f" (tagger={args.llm})" if backend.name == "tag_graph" else ""
    print(f"Running temporal sweep on {len(cases)} cases × {len(OFFSETS_DAYS)} offsets. "
          f"Backend={backend.name}{suffix}")

    per_case_rows: List[Dict] = []
    by_offset: Dict[int, List[Dict[str, float]]] = {o: [] for o in OFFSETS_DAYS}

    for i, case in enumerate(cases, 1):
        n_ans = len(case.answer_session_ids)
        print(f"  [{i}/{len(cases)}] {case.question_id}: {len(case.sessions)} sessions, {n_ans} answer session(s)")
        per_case = per_case_sweep(case, backend, today, k=args.k)
        if not per_case:
            print(f"    skipped — no answer sessions found in haystack")
            continue
        for offset, metrics in per_case.items():
            by_offset[offset].append(metrics)
            per_case_rows.append({
                "backend": backend.name,
                "question_id": case.question_id,
                "offset_days": offset,
                **metrics,
            })

    summary_rows: List[Dict] = []
    print()
    print(f"{'offset':>6} | {'temporal_w':>11} | {'recall@1':>9} | {'recall@3':>9} | {'recall@5':>9} | {'MRR':>9}")
    print("-" * 72)
    for offset in OFFSETS_DAYS:
        metrics_list = by_offset[offset]
        if not metrics_list:
            continue
        avg = {k: statistics.mean(m[k] for m in metrics_list)
               for k in ("recall_at_1", "recall_at_3", "recall_at_5", "mrr")}
        tw = backend.temporal_weight(offset)
        print(f"{offset:>6} | {tw:>11.4f} | {avg['recall_at_1']:>9.3f} | "
              f"{avg['recall_at_3']:>9.3f} | {avg['recall_at_5']:>9.3f} | {avg['mrr']:>9.3f}")
        summary_rows.append({
            "backend": backend.name,
            "offset_days": offset,
            "temporal_weight": round(tw, 4),
            **{k: round(v, 4) for k, v in avg.items()},
            "n_cases": len(metrics_list),
        })

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)
    print(f"\nSummary → {out_path}")

    if args.per_case_output:
        pc_path = Path(args.per_case_output)
        pc_path.parent.mkdir(parents=True, exist_ok=True)
        with pc_path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(per_case_rows[0].keys()))
            w.writeheader()
            w.writerows(per_case_rows)
        print(f"Per-case → {pc_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
