"""Corpus-size sweep for the openclaw baseline (temporal decay disabled).

For each LongMemEval case:
  1. Disable temporal decay (half_life = 0) so age is not a factor.
  2. Seed the store with the case's answer session(s).
  3. Progressively add distractor sessions drawn from the OTHER cases.
  4. At each corpus size, measure recall@k / MRR.

This isolates the natural "forgetting horizon" of openclaw's hybrid
retrieval: as the haystack grows, when does BM25 + embedding stop
ranking the right answer in the top-k?

Embeddings are cached on records — each query only embeds newly added
records, so the sweep runs fast even at large sizes.

Usage (from project root):
    python -m references.eval.corpus_sweep \
        --dataset data/longmemeval_s_cleaned.json \
        --limit 10 \
        --output references/eval/results/openclaw_corpus_sweep.csv
"""
from __future__ import annotations

import argparse
import csv
import random
import statistics
import sys
import tempfile
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional

_HERE = Path(__file__).resolve().parent
_SVC = _HERE.parent
if str(_SVC) not in sys.path:
    sys.path.insert(0, str(_SVC))

from eval.longmemeval_loader import load_dataset
from eval.metrics import mrr, recall_at_k
from eval.openclaw_baseline import HybridConfig, OpenClawMemoryCore


CORPUS_SIZES = [5, 10, 20, 50, 100, 200, 400]


def build_distractor_pool(all_cases, focus_case, seed: int) -> List[dict]:
    """All sessions from cases other than focus_case, shuffled."""
    pool: List[dict] = []
    for case in all_cases:
        if case.question_id == focus_case.question_id:
            continue
        for s in case.sessions:
            body = s.as_text()
            if not body.strip():
                continue
            # Prefix session_id with case id to avoid cross-case collisions.
            pool.append({
                "text": body,
                "session_id": f"{case.question_id}::{s.session_id}",
            })
    rng = random.Random(seed)
    rng.shuffle(pool)
    return pool


def per_case_corpus_sweep(case, distractor_pool, sizes, k=5) -> Dict[int, Dict[str, float]]:
    """Returns {target_size: {n_actual, recall@1, recall@3, recall@5, mrr}}."""
    today = date.today()
    cfg = HybridConfig()
    cfg.temporal_half_life_days = 0.0  # disable temporal decay
    store_dir = Path(tempfile.mkdtemp(prefix="cs-"))
    store = OpenClawMemoryCore(store_dir, cfg)

    # Seed with all answer sessions first.
    answer_sessions = [s for s in case.sessions if s.session_id in case.answer_session_ids]
    if not answer_sessions:
        return {}
    for s in answer_sessions:
        body = s.as_text()
        if body.strip():
            store.add(body, source_id=s.session_id, date=today)

    out: Dict[int, Dict[str, float]] = {}
    pool_idx = 0
    sorted_sizes = sorted(sizes)
    for target in sorted_sizes:
        # Skip sizes smaller than the seed (just answer sessions).
        if target < len(store._records):
            continue

        # Add distractors until we hit target.
        while len(store._records) < target and pool_idx < len(distractor_pool):
            d = distractor_pool[pool_idx]
            store.add(d["text"], source_id=d["session_id"], date=today)
            pool_idx += 1

        actual = len(store._records)
        hits = store.query(case.question, k=k)

        seen, retrieved = set(), []
        for rec, _ in hits:
            if rec.source_id not in seen:
                retrieved.append(rec.source_id)
                seen.add(rec.source_id)

        out[target] = {
            "n_actual": actual,
            "recall_at_1": recall_at_k(retrieved, case.answer_session_ids, 1),
            "recall_at_3": recall_at_k(retrieved, case.answer_session_ids, 3),
            "recall_at_5": recall_at_k(retrieved, case.answer_session_ids, 5),
            "mrr": mrr(retrieved, case.answer_session_ids),
        }

        if pool_idx >= len(distractor_pool) and actual < target:
            # Exhausted pool — record final state and stop.
            break

    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True)
    p.add_argument("--limit", type=int, default=10)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--seed", type=int, default=42, help="distractor-shuffle seed (reproducibility)")
    p.add_argument("--output", required=True)
    p.add_argument("--per-case-output", default=None)
    args = p.parse_args(argv)

    cases = load_dataset(args.dataset)[: args.limit]
    print(f"Running corpus sweep on {len(cases)} cases × {len(CORPUS_SIZES)} sizes...")
    print(f"Temporal decay: DISABLED (half_life_days=0)")
    print(f"Distractor seed: {args.seed}")
    print()

    per_case_rows: List[Dict] = []
    by_size: Dict[int, List[Dict[str, float]]] = {s: [] for s in CORPUS_SIZES}

    for i, case in enumerate(cases, 1):
        pool = build_distractor_pool(cases, case, seed=args.seed)
        n_ans = len(case.answer_session_ids)
        print(f"  [{i}/{len(cases)}] {case.question_id}: {n_ans} answer session(s), "
              f"pool size {len(pool)}")
        result = per_case_corpus_sweep(case, pool, CORPUS_SIZES, k=args.k)
        if not result:
            print(f"    skipped — no answer sessions")
            continue
        for target, metrics in result.items():
            by_size[target].append(metrics)
            per_case_rows.append({
                "question_id": case.question_id,
                "target_size": target,
                **metrics,
            })

    # Aggregate
    summary_rows: List[Dict] = []
    print()
    print(f"{'size':>5} | {'n_actual':>9} | {'recall@1':>9} | {'recall@3':>9} | {'recall@5':>9} | {'MRR':>9}")
    print("-" * 65)
    for size in CORPUS_SIZES:
        metrics_list = by_size[size]
        if not metrics_list:
            continue
        avg_actual = statistics.mean(m["n_actual"] for m in metrics_list)
        avg = {
            key: statistics.mean(m[key] for m in metrics_list)
            for key in ("recall_at_1", "recall_at_3", "recall_at_5", "mrr")
        }
        print(f"{size:>5} | {avg_actual:>9.1f} | {avg['recall_at_1']:>9.3f} | "
              f"{avg['recall_at_3']:>9.3f} | {avg['recall_at_5']:>9.3f} | {avg['mrr']:>9.3f}")
        summary_rows.append({
            "target_size": size,
            "avg_actual": round(avg_actual, 1),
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
