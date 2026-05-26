"""Natural ability of openclaw on the 3 "hard" LongMemEval types.

Tests openclaw with ALL human-tuned weights stripped:
  - vector_only       : pure embedding cosine
  - bm25_only         : pure BM25
  - hybrid_unweighted : 50:50 embedding + BM25

All variants share `temporal_half_life_days=0` (no decay) and
`mmr_lambda=1.0` (no MMR diversity). `pool_size=10000` so the candidate
pool never truncates.

Restricted to the three types where the default openclaw struggles:
  - multi-session     (answer requires multiple sessions)
  - temporal-reasoning (answer depends on time ordering)
  - knowledge-update  (latest version of a fact wins)

For each case, the SAME store is queried under all three variants
(weights are swapped between calls; embeddings cached on records).

No LLM required.

Usage:
    python -m references.eval.type_natural \
        --dataset data/longmemeval_s_cleaned.json \
        --per-type-limit 20 \
        --output references/eval/results/openclaw_type_natural.csv
"""
from __future__ import annotations

import argparse
import csv
import random
import statistics
import sys
import tempfile
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Dict, List, Tuple

_HERE = Path(__file__).resolve().parent
_SVC = _HERE.parent
if str(_SVC) not in sys.path:
    sys.path.insert(0, str(_SVC))

from eval.longmemeval_loader import load_dataset
from eval.metrics import mrr, recall_at_k
from eval.openclaw_baseline import HybridConfig, OpenClawMemoryCore


TARGET_TYPES = [
    "multi-session",
    "temporal-reasoning",
    "knowledge-update",
]

VARIANTS: List[Tuple[str, float, float]] = [
    # (name, vector_weight, keyword_weight)
    ("vector_only",       1.0, 0.0),
    ("bm25_only",         0.0, 1.0),
    ("hybrid_unweighted", 0.5, 0.5),
]


def _make_store() -> OpenClawMemoryCore:
    cfg = HybridConfig()
    cfg.temporal_half_life_days = 0.0
    cfg.mmr_lambda = 1.0
    cfg.pool_size = 10000
    return OpenClawMemoryCore(Path(tempfile.mkdtemp(prefix="tn-")), cfg)


def _metrics(hits, answer_session_ids) -> Dict[str, float]:
    seen, retrieved = set(), []
    for rec, _ in hits:
        if rec.source_id not in seen:
            retrieved.append(rec.source_id)
            seen.add(rec.source_id)
    return {
        "recall_at_1": recall_at_k(retrieved, answer_session_ids, 1),
        "recall_at_3": recall_at_k(retrieved, answer_session_ids, 3),
        "recall_at_5": recall_at_k(retrieved, answer_session_ids, 5),
        "mrr":         mrr(retrieved, answer_session_ids),
    }


def run_case_variants(case, k: int = 5) -> List[Dict]:
    """One store per case; run all variants by mutating weights."""
    store = _make_store()
    today = date.today()
    for s in case.sessions:
        body = s.as_text()
        if body.strip():
            store.add(body, source_id=s.session_id, date=today)

    rows: List[Dict] = []
    for name, vw, kw in VARIANTS:
        store.cfg.vector_weight = vw
        store.cfg.keyword_weight = kw
        hits = store.query(case.question, k=k)
        rows.append({
            "variant": name,
            "n_sessions": len(case.sessions),
            "n_answer_sessions": len(case.answer_session_ids),
            **_metrics(hits, case.answer_session_ids),
        })
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True)
    p.add_argument("--per-type-limit", type=int, default=20)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", required=True)
    p.add_argument("--per-case-output", default=None)
    args = p.parse_args(argv)

    all_cases = load_dataset(args.dataset)
    print(f"Loaded {len(all_cases)} cases.")

    by_type: Dict[str, List] = defaultdict(list)
    for c in all_cases:
        if c.question_type in TARGET_TYPES:
            by_type[c.question_type].append(c)

    rng = random.Random(args.seed)
    sampled: Dict[str, List] = {}
    for t in TARGET_TYPES:
        pool = by_type.get(t, [])
        n = min(args.per_type_limit, len(pool))
        sampled[t] = rng.sample(pool, n) if len(pool) > n else pool
        print(f"  {t:20s} {len(pool)} available, sampling {len(sampled[t])}")

    total = sum(len(v) for v in sampled.values())
    print(f"\nRunning {total} cases × {len(VARIANTS)} variants = {total * len(VARIANTS)} queries")
    print(f"Config: temporal=off, MMR=off (lam=1.0), pool=unlimited\n")

    per_case_rows: List[Dict] = []
    bucket: Dict[Tuple[str, str], List[Dict[str, float]]] = defaultdict(list)

    done = 0
    for t, cases in sampled.items():
        for c in cases:
            done += 1
            variant_rows = run_case_variants(c, k=args.k)
            for row in variant_rows:
                bucket[(t, row["variant"])].append({
                    key: row[key] for key in ("recall_at_1", "recall_at_3", "recall_at_5", "mrr")
                })
                per_case_rows.append({
                    "question_type": t,
                    "question_id":   c.question_id,
                    **row,
                })
            if done % 10 == 0:
                print(f"  [{done}/{total}]")

    # Aggregate
    print()
    header = f"{'question_type':>18} | {'variant':>17} | {'recall@1':>9} | {'recall@3':>9} | {'recall@5':>9} | {'MRR':>9}"
    print(header)
    print("-" * len(header))
    summary_rows: List[Dict] = []
    for t in TARGET_TYPES:
        for name, _, _ in VARIANTS:
            metrics_list = bucket.get((t, name), [])
            if not metrics_list:
                continue
            avg = {
                key: statistics.mean(m[key] for m in metrics_list)
                for key in ("recall_at_1", "recall_at_3", "recall_at_5", "mrr")
            }
            print(f"{t:>18} | {name:>17} | {avg['recall_at_1']:>9.3f} | "
                  f"{avg['recall_at_3']:>9.3f} | {avg['recall_at_5']:>9.3f} | {avg['mrr']:>9.3f}")
            summary_rows.append({
                "question_type": t,
                "variant": name,
                "n_cases": len(metrics_list),
                **{k: round(v, 4) for k, v in avg.items()},
            })
        print("-" * len(header))

    # ASCII comparison: recall@5 per (type, variant)
    print("\nrecall@5 per (type × variant)")
    print("=" * 70)
    width = 40
    for t in TARGET_TYPES:
        print(f"\n[{t}]")
        for name, _, _ in VARIANTS:
            row = next((r for r in summary_rows if r["question_type"] == t and r["variant"] == name), None)
            if not row:
                continue
            v = row["recall_at_5"]
            bar = "█" * int(round(v * width))
            print(f"  {name:>17}  {v:.3f}  {bar}")

    # Save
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
