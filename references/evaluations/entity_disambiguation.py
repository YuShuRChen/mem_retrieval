"""Entity-disambiguation test, unified for openclaw + tag_graph.

Real LongMemEval cases share names — Rachel appears as a person in many
different cases, Alex/Sarah/Emily in many others. These are DIFFERENT people
who happen to share a name.

Test design:
  1. Identify cases where a target name appears prominently (in the question or
     in the answer session).
  2. Build a "same-name distractor pool": sessions from OTHER cases that also
     mention this name (a DIFFERENT person of the same name, different context).
  3. For each focus case, run baseline (original haystack) then +N injected
     same-name distractor sessions, and measure recall@k drop.
  4. All backend.variants are exercised per (case, n_inject):
       --backend openclaw  → vector_only / bm25_only / hybrid_unweighted
       --backend tag_graph → graph_only  / content_only / combined

All sessions dated today (recency neutralized). No LLM needed for openclaw;
tag_graph defaults to --llm dummy.

Usage:
    python -m references.eval.entity_disambiguation --dataset DATA.json \\
        --backend openclaw \\
        --target-names Rachel,Alex,Sarah,Emily \\
        --inject-counts 0,5,15,30 --per-name-limit 10 \\
        --output references/eval/results/entity_openclaw.csv

    python -m references.eval.entity_disambiguation --dataset DATA.json \\
        --backend tag_graph --llm dummy --per-name-limit 10 \\
        --output references/eval/results/entity_taggraph.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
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

from src.evaluations.metrics import mrr, recall_at_k
from src.evaluations._backend import make_backend


def _metrics(retrieved, answer_session_ids) -> Dict[str, float]:
    return {
        "recall_at_1": recall_at_k(retrieved, answer_session_ids, 1),
        "recall_at_3": recall_at_k(retrieved, answer_session_ids, 3),
        "recall_at_5": recall_at_k(retrieved, answer_session_ids, 5),
        "mrr":         mrr(retrieved, answer_session_ids),
    }


def session_mentions_name(session_turns, name: str) -> bool:
    pat = re.compile(rf"\b{re.escape(name)}\b")
    return any(pat.search(t.get("content", "")) for t in session_turns)


def find_focus_cases(all_cases_raw, target_name: str) -> List:
    """Cases where target_name appears in the question or in any answer session."""
    pat = re.compile(rf"\b{re.escape(target_name)}\b")
    out = []
    for item in all_cases_raw:
        if pat.search(item.get("question", "")):
            out.append(item)
            continue
        ans_sids = set(item.get("answer_session_ids") or [])
        sids = item.get("haystack_session_ids") or []
        sessions = item.get("haystack_sessions") or []
        for sid, turns in zip(sids, sessions):
            if sid in ans_sids and session_mentions_name(turns, target_name):
                out.append(item)
                break
    return out


def build_distractor_pool(all_cases_raw, target_name: str, exclude_qid: str) -> List[dict]:
    """Sessions from OTHER cases that mention target_name."""
    pool = []
    for item in all_cases_raw:
        if item.get("question_id") == exclude_qid:
            continue
        sids = item.get("haystack_session_ids") or []
        sessions = item.get("haystack_sessions") or []
        for sid, turns in zip(sids, sessions):
            if session_mentions_name(turns, target_name):
                text = "\n".join(f"{t.get('role', 'user')}: {t.get('content', '')}" for t in turns)
                if text.strip():
                    pool.append({"text": text, "session_id": f"{item['question_id']}::{sid}"})
    return pool


def run_focus_case(item, backend, distractor_pool, n_inject: int, k=5, seed=42) -> List[Dict]:
    """One focus case at one injection level — runs all backend.variants."""
    store = backend.new_store(neutralize_temporal=True)
    today = date.today()

    sids = item.get("haystack_session_ids") or []
    sessions_raw = item.get("haystack_sessions") or []
    for sid, turns in zip(sids, sessions_raw):
        text = "\n".join(f"{t.get('role', 'user')}: {t.get('content', '')}" for t in turns)
        if text.strip():
            backend.add(store, text, source_id=sid, date=today)

    rng = random.Random(seed + n_inject)
    injected = rng.sample(distractor_pool, min(n_inject, len(distractor_pool)))
    for d in injected:
        backend.add(store, d["text"], source_id=d["session_id"], date=today)

    answer_session_ids = item.get("answer_session_ids") or []
    rows = []
    for variant in backend.variants:
        retrieved = backend.query(store, item["question"], k=k, variant=variant)
        rows.append({
            "variant": variant,
            "n_inject": n_inject,
            "n_original": len(sids),
            "n_total": len(sids) + len(injected),
            **_metrics(retrieved, answer_session_ids),
        })
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True)
    p.add_argument("--backend", default="openclaw", choices=["openclaw", "tag_graph"])
    p.add_argument("--llm", default="dummy", help="5W tagger (tag_graph only)")
    p.add_argument("--target-names", default="Rachel,Alex,Sarah,Emily",
                   help="comma-separated names to test")
    p.add_argument("--inject-counts", default="0,5,15,30",
                   help="comma-separated number-of-distractor-sessions to inject")
    p.add_argument("--per-name-limit", type=int, default=10)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", required=True)
    p.add_argument("--per-case-output", default=None)
    args = p.parse_args(argv)

    backend = make_backend(args.backend, llm=args.llm)
    with open(args.dataset, "r", encoding="utf-8") as f:
        all_cases_raw = json.load(f)
    suffix = f" (tagger={args.llm})" if backend.name == "tag_graph" else ""
    print(f"Loaded {len(all_cases_raw)} cases. Backend={backend.name}{suffix}")

    target_names = [n.strip() for n in args.target_names.split(",")]
    inject_counts = [int(x) for x in args.inject_counts.split(",")]

    rng = random.Random(args.seed)
    bucket: Dict[Tuple[str, int, str], List[Dict]] = defaultdict(list)
    per_case_rows: List[Dict] = []

    for name in target_names:
        focus_cases = find_focus_cases(all_cases_raw, name)
        print(f"\n[{name}] {len(focus_cases)} candidate focus cases")
        if not focus_cases:
            continue
        sampled = rng.sample(focus_cases, min(args.per_name_limit, len(focus_cases)))

        for idx, item in enumerate(sampled, 1):
            qid = item["question_id"]
            pool = build_distractor_pool(all_cases_raw, name, exclude_qid=qid)
            print(f"  [{idx}/{len(sampled)}] {qid}: pool {len(pool)} same-name sessions from other cases")

            for n_inject in inject_counts:
                if n_inject > len(pool):
                    continue
                rows = run_focus_case(item, backend, pool, n_inject, k=args.k, seed=args.seed)
                for row in rows:
                    bucket[(name, n_inject, row["variant"])].append({
                        k: row[k] for k in ("recall_at_1", "recall_at_3", "recall_at_5", "mrr")
                    })
                    per_case_rows.append({
                        "backend": backend.name,
                        "target_name": name,
                        "question_id": qid,
                        **row,
                    })

    print()
    print(f"{'name':>8} | {'n_inject':>8} | {'variant':>17} | {'recall@1':>9} | {'recall@3':>9} | {'recall@5':>9} | {'MRR':>9}")
    print("-" * 86)
    summary_rows: List[Dict] = []
    for name in target_names:
        for n_inject in inject_counts:
            for variant in backend.variants:
                metrics_list = bucket.get((name, n_inject, variant), [])
                if not metrics_list:
                    continue
                avg = {k: statistics.mean(m[k] for m in metrics_list)
                       for k in ("recall_at_1", "recall_at_3", "recall_at_5", "mrr")}
                print(f"{name:>8} | {n_inject:>8} | {variant:>17} | {avg['recall_at_1']:>9.3f} | "
                      f"{avg['recall_at_3']:>9.3f} | {avg['recall_at_5']:>9.3f} | {avg['mrr']:>9.3f}")
                summary_rows.append({
                    "backend": backend.name,
                    "target_name": name,
                    "n_inject": n_inject,
                    "variant": variant,
                    "n_cases": len(metrics_list),
                    **{k: round(v, 4) for k, v in avg.items()},
                })
        print("-" * 86)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if summary_rows:
        with out_path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            w.writeheader()
            w.writerows(summary_rows)
        print(f"\nSummary → {out_path}")

    if args.per_case_output and per_case_rows:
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
