"""Side-by-side comparison of multiple result CSVs.

Usage:

    python -m eval.compare \
        eval/results/qwen25_openclaw.csv \
        eval/results/qwen25_graph_memory.csv \
        --output eval/results/compare_headline.csv

Produces two artifacts:

  1. A wide CSV with one row per question_id and one column-group per
     system (predicted, retrieved, recall@5, mrr, f1, judge_correct, ...).
  2. A printed summary table with per-system means and pairwise deltas
     vs the first system passed.

Designed to make `openclaw vs graph_memory` writeups one command away.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, List, Tuple

# Default columns to surface side-by-side. Add more as you grow the schema.
DEFAULT_PERQ_COLS = [
    "predicted",
    "retrieved_session_ids",
    "recall_at_5",
    "mrr",
    "answer_f1",
    "answer_em",
    "judge_correct",
    "tokens_total",
]

DEFAULT_SUMMARY_COLS = [
    "recall_at_1",
    "recall_at_3",
    "recall_at_5",
    "precision_at_5",
    "mrr",
    "answer_f1",
    "answer_em",
    "judge_correct",
    "latency_retrieve_avg_s",
    "latency_answer_avg_s",
    "tokens_total",
]


def load_csv(path: Path) -> Tuple[str, List[Dict[str, str]]]:
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    # System name comes from the rows themselves, falling back to filename.
    system = rows[0].get("system") if rows else None
    if not system:
        system = path.stem
    return system, rows


def build_perq_table(
    csvs: List[Tuple[str, List[Dict[str, str]]]],
    perq_cols: List[str],
) -> Tuple[List[str], List[Dict[str, str]]]:
    by_qid: Dict[str, Dict[str, str]] = {}
    qid_order: List[str] = []
    shared_keys = ("question", "question_type", "gold")

    for system, rows in csvs:
        for r in rows:
            qid = r.get("question_id", "")
            if not qid:
                continue
            if qid not in by_qid:
                by_qid[qid] = {"question_id": qid}
                for k in shared_keys:
                    if r.get(k):
                        by_qid[qid][k] = r[k]
                qid_order.append(qid)
            for c in perq_cols:
                if c in r:
                    by_qid[qid][f"{system}__{c}"] = r[c]

    # Build header in stable order.
    header: List[str] = ["question_id"]
    for k in shared_keys:
        if any(k in row for row in by_qid.values()):
            header.append(k)
    for system, _ in csvs:
        for c in perq_cols:
            col = f"{system}__{c}"
            if any(col in row for row in by_qid.values()):
                header.append(col)
    out = [by_qid[q] for q in qid_order]
    return header, out


def summarize(
    csvs: List[Tuple[str, List[Dict[str, str]]]],
    summary_cols: List[str],
) -> List[Dict[str, object]]:
    out: List[Dict[str, object]] = []
    for system, rows in csvs:
        s: Dict[str, object] = {"system": system, "n_cases": len(rows)}
        for c in summary_cols:
            vals: List[float] = []
            for r in rows:
                v = r.get(c, "")
                if v in ("", None):
                    continue
                try:
                    vals.append(float(v))
                except ValueError:
                    continue
            s[c] = sum(vals) / len(vals) if vals else float("nan")
        out.append(s)
    return out


def print_summary(summary: List[Dict[str, object]], cols: List[str]) -> None:
    if not summary:
        print("(no rows)")
        return
    headers = ["system", "n"] + cols
    rows: List[List[str]] = []
    base = summary[0]
    for s in summary:
        row = [str(s["system"]), str(s["n_cases"])]
        for c in cols:
            v = s.get(c)
            cell = f"{v:.4f}" if isinstance(v, float) else str(v)
            if s is not base and isinstance(v, float) and isinstance(base.get(c), float):
                delta = v - base[c]  # type: ignore[operator]
                cell += f" ({'+' if delta >= 0 else ''}{delta:.4f})"
            row.append(cell)
        rows.append(row)

    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]
    sep = "  "
    print(sep.join(h.ljust(widths[i]) for i, h in enumerate(headers)))
    print(sep.join("-" * w for w in widths))
    for r in rows:
        print(sep.join(c.ljust(widths[i]) for i, c in enumerate(r)))


def write_csv(path: Path, header: List[str], rows: List[Dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main(argv: List[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Compare result CSVs side-by-side")
    p.add_argument("csvs", nargs="+", help="result CSVs (first one is the baseline for deltas)")
    p.add_argument("--output", default=None, help="wide per-question CSV")
    p.add_argument("--perq-cols", nargs="*", default=DEFAULT_PERQ_COLS)
    p.add_argument("--summary-cols", nargs="*", default=DEFAULT_SUMMARY_COLS)
    args = p.parse_args(argv)

    csvs = [load_csv(Path(p)) for p in args.csvs]

    print("\n=== summary ===\n")
    summary = summarize(csvs, args.summary_cols)
    print_summary(summary, args.summary_cols)

    if args.output:
        header, rows = build_perq_table(csvs, args.perq_cols)
        write_csv(Path(args.output), header, rows)
        print(f"\nper-question table → {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
