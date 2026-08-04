"""Paired bootstrap significance test: TagGraph-side CSV vs openclaw report.json.

Pairs per-question metrics by question_id, then bootstrap-resamples questions
(with replacement) to get a CI on the mean difference and a two-sided p-value
(fraction of resamples where the sign of the mean diff flips, doubled, floored
at 1/n_boot). Run per question_type and overall.

Usage:
  python3 references/evaluations/paired_bootstrap.py \
      --csv references/evaluations/results/offline_eval_dense_gpt-oss.csv \
      --report eval/results/openclaw_notes/report_s_cleaned_gpt-oss_n500.json \
      [--metrics recall_at_1,recall_at_5,mrr] [--n-boot 10000] [--seed 0]
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

METRIC_KEYS = {  # csv column -> report perInstance key
    "recall_at_1": "recall_at_1",
    "recall_at_3": None,  # openclaw report has no r@3
    "recall_at_5": "recall_at_5",
    "mrr": "mrr",
}


def load_pairs(csv_path: Path, report_path: Path, metric: str):
    """Return {question_type: [(ours, theirs), ...]} paired by question_id."""
    report_key = METRIC_KEYS[metric]
    if report_key is None:
        raise ValueError(f"openclaw report does not provide {metric}")
    theirs = {}
    qtype = {}
    for inst in json.loads(report_path.read_text())["perInstance"]:
        theirs[inst["question_id"]] = float(inst[report_key])
        qtype[inst["question_id"]] = inst["question_type"]
    pairs = defaultdict(list)
    for row in csv.DictReader(open(csv_path)):
        qid = row["question_id"]
        if qid not in theirs:
            continue
        p = (float(row[metric]), theirs[qid])
        pairs[qtype[qid]].append(p)
        pairs["overall"].append(p)
    return pairs


def bootstrap(pairs, n_boot: int, rng) -> dict:
    arr = np.asarray(pairs)  # (n, 2)
    diffs = arr[:, 0] - arr[:, 1]
    observed = diffs.mean()
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    means = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    if observed >= 0:
        tail = (means <= 0).mean()
    else:
        tail = (means >= 0).mean()
    p = max(min(2 * tail, 1.0), 1.0 / n_boot)
    return {"n": len(diffs), "ours": arr[:, 0].mean(), "theirs": arr[:, 1].mean(),
            "diff": observed, "ci_lo": lo, "ci_hi": hi, "p": p}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--metrics", default="recall_at_1,recall_at_5,mrr")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    for metric in args.metrics.split(","):
        pairs = load_pairs(Path(args.csv), Path(args.report), metric)
        print(f"\n=== {metric} (ours − openclaw), n_boot={args.n_boot} ===")
        print(f"{'question_type':28s} {'n':>4s} {'ours':>7s} {'theirs':>7s} "
              f"{'diff':>7s} {'95% CI':>18s} {'p':>8s}")
        for t in sorted(pairs, key=lambda t: (t != "overall", t)):
            r = bootstrap(pairs[t], args.n_boot, rng)
            sig = " *" if r["p"] < 0.05 else ""
            print(f"{t:28s} {r['n']:4d} {r['ours']:7.3f} {r['theirs']:7.3f} "
                  f"{r['diff']:+7.3f} [{r['ci_lo']:+7.3f},{r['ci_hi']:+7.3f}] "
                  f"{r['p']:8.4f}{sig}")


if __name__ == "__main__":
    main()
