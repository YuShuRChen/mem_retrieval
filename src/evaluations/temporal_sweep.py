"""Temporal-decay sweep for the openclaw baseline.

For each LongMemEval case:
  1. Ingest all sessions once with date = today (warm the embedding cache
     with a throwaway query so cosine scores are stable across offsets).
  2. For each offset in OFFSETS_DAYS, mutate the answer-session record
     dates to (today - offset), then re-query and compute recall@k / MRR.
  3. Aggregate across cases.

This isolates temporal decay's effect: BM25, embedding, content, and
distractor dates are all held constant; only the answer session's age
changes. Run without an LLM — recall is purely a retrieval metric.

Usage (from project root):
    python -m references.eval.temporal_sweep \
        --dataset data/longmemeval_s_cleaned.json \
        --limit 10 \
        --output references/eval/results/openclaw_temporal_sweep.csv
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
_SVC = _HERE.parent
if str(_SVC) not in sys.path:
    sys.path.insert(0, str(_SVC))

import tempfile

from eval.longmemeval_loader import load_dataset
from eval.metrics import mrr, recall_at_k
from eval.openclaw_baseline import HybridConfig, OpenClawMemoryCore


OFFSETS_DAYS = [0, 10, 30, 60, 90, 180, 365]


def per_case_sweep(case, today: date, k: int = 5) -> Dict[int, Dict[str, float]]:
    """Run one case through every offset. Returns {offset: {metric: value}}."""
    store_dir = Path(tempfile.mkdtemp(prefix="ts-"))
    store = OpenClawMemoryCore(store_dir, HybridConfig())

    answer_record_idxs: List[int] = []
    for s in case.sessions:
        body = s.as_text()
        if not body.strip():
            continue
        store.add(body, source_id=s.session_id, date=today)
        rec_idx = len(store._records) - 1
        if s.session_id in case.answer_session_ids:
            answer_record_idxs.append(rec_idx)

    if not answer_record_idxs:
        return {}

    # Warm embedding cache so cosine scores are stable across offsets.
    _ = store.query(case.question, k=k)

    out: Dict[int, Dict[str, float]] = {}
    for offset in OFFSETS_DAYS:
        target = today - timedelta(days=offset)
        for idx in answer_record_idxs:
            store._records[idx].date = target

        hits = store.query(case.question, k=k)

        seen, retrieved = set(), []
        for rec, _ in hits:
            if rec.source_id not in seen:
                retrieved.append(rec.source_id)
                seen.add(rec.source_id)

        out[offset] = {
            "recall_at_1": recall_at_k(retrieved, case.answer_session_ids, 1),
            "recall_at_3": recall_at_k(retrieved, case.answer_session_ids, 3),
            "recall_at_5": recall_at_k(retrieved, case.answer_session_ids, 5),
            "mrr": mrr(retrieved, case.answer_session_ids),
        }
    return out


def _temporal_weight(offset: int, half_life: float = 30.0) -> float:
    return 0.5 ** (offset / half_life)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True)
    p.add_argument("--limit", type=int, default=10)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--output", required=True)
    p.add_argument("--per-case-output", default=None,
                   help="optional CSV with per-(case, offset) detail rows")
    args = p.parse_args(argv)

    cases = load_dataset(args.dataset)[: args.limit]
    today = date.today()

    print(f"Running temporal sweep on {len(cases)} cases × {len(OFFSETS_DAYS)} offsets...")

    per_case_rows: List[Dict] = []
    by_offset: Dict[int, List[Dict[str, float]]] = {o: [] for o in OFFSETS_DAYS}

    for i, case in enumerate(cases, 1):
        n_ans = len(case.answer_session_ids)
        print(f"  [{i}/{len(cases)}] {case.question_id}: {len(case.sessions)} sessions, {n_ans} answer session(s)")
        per_case = per_case_sweep(case, today, k=args.k)
        if not per_case:
            print(f"    skipped — no answer sessions found in haystack")
            continue
        for offset, metrics in per_case.items():
            by_offset[offset].append(metrics)
            per_case_rows.append({
                "question_id": case.question_id,
                "offset_days": offset,
                **metrics,
            })

    # Aggregate
    summary_rows: List[Dict] = []
    print()
    print(f"{'offset':>6} | {'temporal_w':>11} | {'recall@1':>9} | {'recall@3':>9} | {'recall@5':>9} | {'MRR':>9}")
    print("-" * 72)
    for offset in OFFSETS_DAYS:
        metrics_list = by_offset[offset]
        if not metrics_list:
            continue
        avg = {
            key: statistics.mean(m[key] for m in metrics_list)
            for key in ("recall_at_1", "recall_at_3", "recall_at_5", "mrr")
        }
        tw = _temporal_weight(offset)
        print(f"{offset:>6} | {tw:>11.4f} | {avg['recall_at_1']:>9.3f} | "
              f"{avg['recall_at_3']:>9.3f} | {avg['recall_at_5']:>9.3f} | {avg['mrr']:>9.3f}")
        summary_rows.append({
            "offset_days": offset,
            "temporal_weight": round(tw, 4),
            **{k: round(v, 4) for k, v in avg.items()},
            "n_cases": len(metrics_list),
        })

    # Save CSVs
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
