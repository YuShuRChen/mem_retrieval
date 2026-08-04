"""Natural ability on the 3 "hard" LongMemEval types, unified for openclaw + tag_graph.

Tests each backend with ALL human-tuned weights stripped, on the three types
where retrieval is hardest:
  - multi-session     (answer requires multiple sessions)
  - temporal-reasoning (answer depends on time ordering)
  - knowledge-update   (latest version of a fact wins)

Per-backend variant axis:
  --backend openclaw   : vector_only / bm25_only / hybrid_unweighted
                         (half_life=0, mmr_lambda=1, pool=10000)
  --backend tag_graph  : graph_only  / content_only / combined
                         (sessions dated today; recency=1.0)

For each case the SAME store is queried under all backend.variants
(weights / mode are swapped between calls; embeddings or graph are reused).

Usage:
    python -m references.eval.type_natural --dataset DATA.json \\
        --backend openclaw --per-type-limit 20 \\
        --output references/eval/results/type_natural_openclaw.csv

    python -m references.eval.type_natural --dataset DATA.json \\
        --backend tag_graph --llm dummy --per-type-limit 20 \\
        --output references/eval/results/type_natural_taggraph.csv
"""
from __future__ import annotations

import argparse
import csv
import random
import statistics
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Dict, List, Tuple

_HERE = Path(__file__).resolve().parent
_SVC = _HERE.parent.parent  # repo root (so 'src.' imports resolve)
if str(_SVC) not in sys.path:
    sys.path.insert(0, str(_SVC))

from src.evaluations.longmemeval_loader import load_dataset
from src.evaluations.metrics import mrr, recall_at_k
from src.evaluations._backend import make_backend


TARGET_TYPES = ["multi-session", "temporal-reasoning", "knowledge-update"]


def _metrics(retrieved, answer_session_ids) -> Dict[str, float]:
    return {
        "recall_at_1": recall_at_k(retrieved, answer_session_ids, 1),
        "recall_at_3": recall_at_k(retrieved, answer_session_ids, 3),
        "recall_at_5": recall_at_k(retrieved, answer_session_ids, 5),
        "mrr":         mrr(retrieved, answer_session_ids),
    }


def run_case_variants(case, backend, k: int = 5) -> List[Dict]:
    """One store per case; run all backend.variants by swapping the variant arg."""
    store = backend.new_store(neutralize_temporal=True, neutralize_mmr=True, mmr_pool=10000)
    today = date.today()
    for s in case.sessions:
        body = s.as_text()
        if body.strip():
            backend.add(store, body, source_id=s.session_id, date=today)

    rows: List[Dict] = []
    for variant in backend.variants:
        retrieved = backend.query(store, case.question, k=k, variant=variant)
        rows.append({
            "variant": variant,
            "n_sessions": len(case.sessions),
            "n_answer_sessions": len(case.answer_session_ids),
            **_metrics(retrieved, case.answer_session_ids),
        })
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True)
    p.add_argument("--backend", default="openclaw", choices=["openclaw", "tag_graph"])
    p.add_argument("--llm", default="dummy", help="5W tagger (tag_graph only)")
    p.add_argument("--per-type-limit", type=int, default=20)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", required=True)
    p.add_argument("--per-case-output", default=None)
    args = p.parse_args(argv)

    backend = make_backend(args.backend, llm=args.llm)
    all_cases = load_dataset(args.dataset)
    suffix = f" (tagger={args.llm})" if backend.name == "tag_graph" else ""
    print(f"Loaded {len(all_cases)} cases. Backend={backend.name}{suffix}")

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
    print(f"\nRunning {total} cases × {len(backend.variants)} variants = {total * len(backend.variants)} queries\n")

    per_case_rows: List[Dict] = []
    bucket: Dict[Tuple[str, str], List[Dict[str, float]]] = defaultdict(list)

    done = 0
    for t, cases in sampled.items():
        for c in cases:
            done += 1
            variant_rows = run_case_variants(c, backend, k=args.k)
            for row in variant_rows:
                bucket[(t, row["variant"])].append({
                    k: row[k] for k in ("recall_at_1", "recall_at_3", "recall_at_5", "mrr")
                })
                per_case_rows.append({
                    "backend": backend.name,
                    "question_type": t,
                    "question_id": c.question_id,
                    **row,
                })
            if done % 10 == 0:
                print(f"  [{done}/{total}]")

    print()
    header = f"{'question_type':>18} | {'variant':>17} | {'recall@1':>9} | {'recall@3':>9} | {'recall@5':>9} | {'MRR':>9}"
    print(header)
    print("-" * len(header))
    summary_rows: List[Dict] = []
    for t in TARGET_TYPES:
        for variant in backend.variants:
            metrics_list = bucket.get((t, variant), [])
            if not metrics_list:
                continue
            avg = {k: statistics.mean(m[k] for m in metrics_list)
                   for k in ("recall_at_1", "recall_at_3", "recall_at_5", "mrr")}
            print(f"{t:>18} | {variant:>17} | {avg['recall_at_1']:>9.3f} | "
                  f"{avg['recall_at_3']:>9.3f} | {avg['recall_at_5']:>9.3f} | {avg['mrr']:>9.3f}")
            summary_rows.append({
                "backend": backend.name,
                "question_type": t,
                "variant": variant,
                "n_cases": len(metrics_list),
                **{k: round(v, 4) for k, v in avg.items()},
            })
        print("-" * len(header))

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
