"""Natural decay curves for the openclaw baseline — no human-tuned weights.

Compares three retrieval modes with all decay knobs neutralized:

  - vector_only      : pure embedding cosine (no BM25, no MMR, no decay)
  - bm25_only        : pure BM25 (no embedding, no MMR, no decay)
  - hybrid_unweighted: 50:50 embedding + BM25 (no MMR, no decay)

All variants share `temporal_half_life_days=0` (no time penalty) and
`mmr_lambda=1.0` (MMR collapses to top-k by raw relevance).
`pool_size=10000` so the MMR pool never truncates the corpus.

For each LongMemEval case:
  1. Build a fresh store, seed with answer session(s).
  2. Incrementally add distractor sessions from OTHER cases.
  3. At each target size, run all three variants by mutating
     `cfg.vector_weight / keyword_weight` between queries.
  4. Embeddings are cached on records → only embedded once per record.

Usage (from project root):
    python -m references.eval.natural_decay \
        --dataset data/longmemeval_s_cleaned.json \
        --limit 10 \
        --output references/eval/results/openclaw_natural_decay.csv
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
from typing import Dict, List, Tuple

_HERE = Path(__file__).resolve().parent
_SVC = _HERE.parent
if str(_SVC) not in sys.path:
    sys.path.insert(0, str(_SVC))

from eval.longmemeval_loader import load_dataset
from eval.metrics import mrr, recall_at_k
from eval.openclaw_baseline import HybridConfig, OpenClawMemoryCore


CORPUS_SIZES = [5, 8, 12, 16, 20, 25, 30, 40, 50, 70, 100, 130, 160, 200, 250, 300, 350, 400]

VARIANTS: List[Tuple[str, float, float]] = [
    # (name, vector_weight, keyword_weight)
    ("vector_only",       1.0, 0.0),
    ("bm25_only",         0.0, 1.0),
    ("hybrid_unweighted", 0.5, 0.5),
]


def build_distractor_pool(all_cases, focus_case, seed: int) -> List[dict]:
    pool: List[dict] = []
    for case in all_cases:
        if case.question_id == focus_case.question_id:
            continue
        for s in case.sessions:
            body = s.as_text()
            if not body.strip():
                continue
            pool.append({
                "text": body,
                "session_id": f"{case.question_id}::{s.session_id}",
            })
    random.Random(seed).shuffle(pool)
    return pool


def _make_store() -> OpenClawMemoryCore:
    cfg = HybridConfig()
    cfg.temporal_half_life_days = 0.0   # no time decay
    cfg.mmr_lambda = 1.0                # MMR → pure relevance
    cfg.pool_size = 10000               # no pool truncation
    return OpenClawMemoryCore(Path(tempfile.mkdtemp(prefix="nd-")), cfg)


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


def per_case_sweep(case, distractor_pool, sizes, k=5) -> List[Dict]:
    """Returns list of rows: {variant, target_size, n_actual, metrics...}."""
    today = date.today()
    store = _make_store()

    answer_sessions = [s for s in case.sessions if s.session_id in case.answer_session_ids]
    if not answer_sessions:
        return []
    for s in answer_sessions:
        body = s.as_text()
        if body.strip():
            store.add(body, source_id=s.session_id, date=today)

    rows: List[Dict] = []
    pool_idx = 0
    for target in sorted(sizes):
        if target < len(store._records):
            continue
        while len(store._records) < target and pool_idx < len(distractor_pool):
            d = distractor_pool[pool_idx]
            store.add(d["text"], source_id=d["session_id"], date=today)
            pool_idx += 1
        actual = len(store._records)

        # Run all three variants by mutating the weights.
        # First variant call triggers embedding for any new records; subsequent
        # variants reuse cached embeddings.
        for name, vw, kw in VARIANTS:
            store.cfg.vector_weight = vw
            store.cfg.keyword_weight = kw
            hits = store.query(case.question, k=k)
            rows.append({
                "variant": name,
                "target_size": target,
                "n_actual": actual,
                **_metrics(hits, case.answer_session_ids),
            })

        if pool_idx >= len(distractor_pool) and actual < target:
            break

    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True)
    p.add_argument("--limit", type=int, default=10)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", required=True)
    p.add_argument("--per-case-output", default=None)
    args = p.parse_args(argv)

    cases = load_dataset(args.dataset)[: args.limit]
    print(f"Natural decay curves: {len(cases)} cases × {len(CORPUS_SIZES)} sizes × {len(VARIANTS)} variants")
    print(f"Config: temporal=off, MMR=off (lam=1.0), pool=unlimited")
    print()

    per_case_rows: List[Dict] = []
    # (variant, size) -> list of per-case metric dicts
    bucket: Dict[Tuple[str, int], List[Dict[str, float]]] = {}

    for i, case in enumerate(cases, 1):
        pool = build_distractor_pool(cases, case, seed=args.seed)
        print(f"  [{i}/{len(cases)}] {case.question_id}: pool {len(pool)}")
        case_rows = per_case_sweep(case, pool, CORPUS_SIZES, k=args.k)
        if not case_rows:
            print(f"    skipped — no answer sessions")
            continue
        for row in case_rows:
            key = (row["variant"], row["target_size"])
            bucket.setdefault(key, []).append({
                k: row[k] for k in ("recall_at_1", "recall_at_3", "recall_at_5", "mrr")
            })
            per_case_rows.append({"question_id": case.question_id, **row})

    # Aggregate
    print()
    print(f"{'variant':>17} | {'size':>5} | {'recall@1':>9} | {'recall@3':>9} | {'recall@5':>9} | {'MRR':>9}")
    print("-" * 78)
    summary_rows: List[Dict] = []
    for name, _, _ in VARIANTS:
        for size in CORPUS_SIZES:
            metrics_list = bucket.get((name, size), [])
            if not metrics_list:
                continue
            avg = {
                key: statistics.mean(m[key] for m in metrics_list)
                for key in ("recall_at_1", "recall_at_3", "recall_at_5", "mrr")
            }
            print(f"{name:>17} | {size:>5} | {avg['recall_at_1']:>9.3f} | "
                  f"{avg['recall_at_3']:>9.3f} | {avg['recall_at_5']:>9.3f} | {avg['mrr']:>9.3f}")
            summary_rows.append({
                "variant": name,
                "target_size": size,
                **{k: round(v, 4) for k, v in avg.items()},
                "n_cases": len(metrics_list),
            })
        print("-" * 78)

    # ASCII plot of recall@1 for quick visual comparison
    print("\nrecall@1 vs corpus size (ASCII)")
    print("=" * 60)
    series: Dict[str, List[Tuple[int, float]]] = {n: [] for n, _, _ in VARIANTS}
    for row in summary_rows:
        series[row["variant"]].append((row["target_size"], row["recall_at_1"]))
    width = 40
    for name, points in series.items():
        print(f"\n[{name}]")
        for size, val in points:
            bar = "█" * int(round(val * width))
            print(f"  size={size:>4}  {val:.3f}  {bar}")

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
