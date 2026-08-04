"""Natural decay curves, unified for openclaw + tag_graph (no human-tuned weights).

Compares each backend's retrieval modes with all decay knobs neutralized:

  --backend openclaw   variants: vector_only / bm25_only / hybrid_unweighted
                       (half_life=0, MMR lambda=1.0, pool=10000)
  --backend tag_graph  variants: graph_only / content_only / combined
                       (sessions dated today → recency=1.0)

For each LongMemEval case:
  1. Build a fresh store, seed with answer session(s).
  2. Incrementally add distractor sessions from OTHER cases.
  3. At each target size, run all backend.variants by toggling the variant
     between queries (the same store is reused across variants — for
     openclaw this just mutates weights; for tag_graph it just passes a
     different `mode` to retrieve()).

Usage:
    python -m references.eval.natural_decay --dataset DATA.json \\
        --backend openclaw --limit 10 \\
        --output references/eval/results/natural_decay_openclaw.csv

    python -m references.eval.natural_decay --dataset DATA.json \\
        --backend tag_graph --llm dummy --limit 10 \\
        --output references/eval/results/natural_decay_taggraph.csv
"""
from __future__ import annotations

import argparse
import csv
import random
import statistics
import sys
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


CORPUS_SIZES = [5, 8, 12, 16, 20, 25, 30, 40, 50, 70, 100, 130, 160, 200, 250, 300, 350, 400]


def build_distractor_pool(all_cases, focus_case, seed: int) -> List[dict]:
    pool: List[dict] = []
    for case in all_cases:
        if case.question_id == focus_case.question_id:
            continue
        for s in case.sessions:
            body = s.as_text()
            if not body.strip():
                continue
            pool.append({"text": body, "session_id": f"{case.question_id}::{s.session_id}"})
    random.Random(seed).shuffle(pool)
    return pool


def _metrics(retrieved, answer_session_ids) -> Dict[str, float]:
    return {
        "recall_at_1": recall_at_k(retrieved, answer_session_ids, 1),
        "recall_at_3": recall_at_k(retrieved, answer_session_ids, 3),
        "recall_at_5": recall_at_k(retrieved, answer_session_ids, 5),
        "mrr":         mrr(retrieved, answer_session_ids),
    }


def per_case_sweep(case, backend, distractor_pool, sizes, k=5) -> List[Dict]:
    """Returns list of rows: {variant, target_size, n_actual, metrics...}."""
    today = date.today()
    # Strip all decay knobs the backend exposes (no-op for backends without them).
    store = backend.new_store(neutralize_temporal=True, neutralize_mmr=True, mmr_pool=10000)

    answer_sessions = [s for s in case.sessions if s.session_id in case.answer_session_ids]
    if not answer_sessions:
        return []
    for s in answer_sessions:
        body = s.as_text()
        if body.strip():
            backend.add(store, body, source_id=s.session_id, date=today)

    rows: List[Dict] = []
    pool_idx = 0
    for target in sorted(sizes):
        if target < backend.n_records(store):
            continue
        while backend.n_records(store) < target and pool_idx < len(distractor_pool):
            d = distractor_pool[pool_idx]
            backend.add(store, d["text"], source_id=d["session_id"], date=today)
            pool_idx += 1
        actual = backend.n_records(store)

        for variant in backend.variants:
            retrieved = backend.query(store, case.question, k=k, variant=variant)
            rows.append({
                "variant": variant,
                "target_size": target,
                "n_actual": actual,
                **_metrics(retrieved, case.answer_session_ids),
            })

        if pool_idx >= len(distractor_pool) and actual < target:
            break

    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True)
    p.add_argument("--backend", default="openclaw", choices=["openclaw", "tag_graph"])
    p.add_argument("--llm", default="dummy", help="5W tagger (tag_graph only)")
    p.add_argument("--limit", type=int, default=10)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", required=True)
    p.add_argument("--per-case-output", default=None)
    args = p.parse_args(argv)

    backend = make_backend(args.backend, llm=args.llm)
    cases = load_dataset(args.dataset)[: args.limit]
    suffix = f" (tagger={args.llm})" if backend.name == "tag_graph" else ""
    print(f"Natural decay curves: {len(cases)} cases × {len(CORPUS_SIZES)} sizes × {len(backend.variants)} variants")
    print(f"Backend={backend.name}{suffix}. All decay knobs neutralized.\n")

    per_case_rows: List[Dict] = []
    bucket: Dict[Tuple[str, int], List[Dict[str, float]]] = {}

    for i, case in enumerate(cases, 1):
        pool = build_distractor_pool(cases, case, seed=args.seed)
        print(f"  [{i}/{len(cases)}] {case.question_id}: pool {len(pool)}")
        case_rows = per_case_sweep(case, backend, pool, CORPUS_SIZES, k=args.k)
        if not case_rows:
            print(f"    skipped — no answer sessions")
            continue
        for row in case_rows:
            key = (row["variant"], row["target_size"])
            bucket.setdefault(key, []).append({
                k: row[k] for k in ("recall_at_1", "recall_at_3", "recall_at_5", "mrr")
            })
            per_case_rows.append({"backend": backend.name, "question_id": case.question_id, **row})

    print()
    print(f"{'variant':>17} | {'size':>5} | {'recall@1':>9} | {'recall@3':>9} | {'recall@5':>9} | {'MRR':>9}")
    print("-" * 78)
    summary_rows: List[Dict] = []
    for variant in backend.variants:
        for size in CORPUS_SIZES:
            metrics_list = bucket.get((variant, size), [])
            if not metrics_list:
                continue
            avg = {k: statistics.mean(m[k] for m in metrics_list)
                   for k in ("recall_at_1", "recall_at_3", "recall_at_5", "mrr")}
            print(f"{variant:>17} | {size:>5} | {avg['recall_at_1']:>9.3f} | "
                  f"{avg['recall_at_3']:>9.3f} | {avg['recall_at_5']:>9.3f} | {avg['mrr']:>9.3f}")
            summary_rows.append({
                "backend": backend.name,
                "variant": variant,
                "target_size": size,
                **{k: round(v, 4) for k, v in avg.items()},
                "n_cases": len(metrics_list),
            })
        print("-" * 78)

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
