"""Per-question-type retrieval breakdown, unified for openclaw + tag_graph.

LongMemEval has 6 question types — `single-session-user` is the "easy" case.
This script measures retrieval quality on each type separately, against either
backend:

  --backend openclaw   : default OpenClawMemoryCore (vector 0.6 / kw 0.4 + MMR
                         + 30d half-life; ingest dates pinned to today so the
                         half-life is a no-op and this isolates content match)
  --backend tag_graph  : TagGraphIndex with the chosen --llm tagger and the
                         default `combined` retrieval mode (tags + content)

No LLM is required for --backend openclaw; --backend tag_graph defaults to
the offline `dummy` tagger.

Usage:
    python -m references.eval.type_breakdown \
        --dataset data/longmemeval_s_cleaned.json \
        --backend openclaw \
        --per-type-limit 20 \
        --output references/eval/results/type_breakdown_openclaw.csv

    python -m references.eval.type_breakdown \
        --dataset data/longmemeval_s_cleaned.json \
        --backend tag_graph --llm dummy \
        --per-type-limit 20 \
        --output references/eval/results/type_breakdown_taggraph.csv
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
from typing import Dict, List

_HERE = Path(__file__).resolve().parent
_SVC = _HERE.parent.parent  # repo root (so 'src.' imports resolve)
if str(_SVC) not in sys.path:
    sys.path.insert(0, str(_SVC))

from src.evaluations.longmemeval_loader import load_dataset
from src.evaluations.metrics import mrr, recall_at_k
from src.evaluations._backend import make_backend


QUESTION_TYPES = [
    "single-session-user",
    "single-session-assistant",
    "single-session-preference",
    "multi-session",
    "temporal-reasoning",
    "knowledge-update",
]


def run_case(case, backend, k: int = 5) -> Dict[str, float]:
    """Ingest case haystack, query once with default retrieval, return metrics."""
    store = backend.new_store()
    today = date.today()
    for s in case.sessions:
        body = s.as_text()
        if body.strip():
            backend.add(store, body, source_id=s.session_id, date=today)

    retrieved = backend.query(store, case.question, k=k)
    return {
        "recall_at_1": recall_at_k(retrieved, case.answer_session_ids, 1),
        "recall_at_3": recall_at_k(retrieved, case.answer_session_ids, 3),
        "recall_at_5": recall_at_k(retrieved, case.answer_session_ids, 5),
        "mrr":         mrr(retrieved, case.answer_session_ids),
        "n_sessions":  len(case.sessions),
        "n_answer_sessions": len(case.answer_session_ids),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True)
    p.add_argument("--backend", default="openclaw", choices=["openclaw", "tag_graph"])
    p.add_argument("--llm", default="dummy", help="5W tagger (tag_graph only): dummy | lmstudio | gemini | openai")
    p.add_argument("--per-type-limit", type=int, default=20)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", required=True)
    p.add_argument("--per-case-output", default=None)
    args = p.parse_args(argv)

    backend = make_backend(args.backend, llm=args.llm)
    all_cases = load_dataset(args.dataset)
    suffix = f" (tagger={args.llm})" if backend.name == "tag_graph" else ""
    print(f"Loaded {len(all_cases)} cases. Backend={backend.name}{suffix}. Sampling {args.per_type_limit} per type.")

    by_type: Dict[str, List] = defaultdict(list)
    for c in all_cases:
        by_type[c.question_type].append(c)

    rng = random.Random(args.seed)
    sampled: Dict[str, List] = {}
    for t in QUESTION_TYPES:
        pool = by_type.get(t, [])
        if not pool:
            print(f"  WARN: no cases of type {t}")
            continue
        n = min(args.per_type_limit, len(pool))
        sampled[t] = rng.sample(pool, n) if len(pool) > n else pool

    per_case_rows: List[Dict] = []
    by_type_metrics: Dict[str, List[Dict[str, float]]] = defaultdict(list)

    total = sum(len(v) for v in sampled.values())
    done = 0
    print(f"\nRunning {total} cases total...")
    for t, cases in sampled.items():
        for c in cases:
            done += 1
            metrics = run_case(c, backend, k=args.k)
            by_type_metrics[t].append(metrics)
            per_case_rows.append({"question_type": t, "question_id": c.question_id, **metrics})
            if done % 10 == 0:
                print(f"  [{done}/{total}]")

    print()
    print(f"{'question_type':>28} | {'n':>3} | {'recall@1':>9} | {'recall@3':>9} | {'recall@5':>9} | {'MRR':>9} | {'avg_sess':>8}")
    print("-" * 100)
    summary_rows: List[Dict] = []
    for t in QUESTION_TYPES:
        metrics_list = by_type_metrics.get(t, [])
        if not metrics_list:
            continue
        avg = {k: statistics.mean(m[k] for m in metrics_list)
               for k in ("recall_at_1", "recall_at_3", "recall_at_5", "mrr")}
        avg_sess = statistics.mean(m["n_sessions"] for m in metrics_list)
        avg_ans = statistics.mean(m["n_answer_sessions"] for m in metrics_list)
        print(f"{t:>28} | {len(metrics_list):>3} | {avg['recall_at_1']:>9.3f} | "
              f"{avg['recall_at_3']:>9.3f} | {avg['recall_at_5']:>9.3f} | "
              f"{avg['mrr']:>9.3f} | {avg_sess:>8.1f}")
        summary_rows.append({
            "backend": backend.name,
            "question_type": t,
            "n_cases": len(metrics_list),
            **{k: round(v, 4) for k, v in avg.items()},
            "avg_sessions_per_case": round(avg_sess, 1),
            "avg_answer_sessions": round(avg_ans, 2),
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
            w = csv.DictWriter(f, fieldnames=["backend"] + list(per_case_rows[0].keys()))
            w.writeheader()
            for row in per_case_rows:
                w.writerow({"backend": backend.name, **row})
        print(f"Per-case → {pc_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
