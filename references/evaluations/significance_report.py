"""Paired bootstrap CIs for the paper's headline comparisons.

Covers every comparison for which per-question data exists locally:
  - LongMemEval-S: openclaw notes (gpt-oss / qwen3) vs native  (MRR)
  - ATANT core:    openclaw notes vs native                    (strict MRR)
  - ATANT core:    TagGraph variant pairs (our runs)           (strict MRR)
  - ATANT core:    TagGraph stopwords vs openclaw native
  - (BM25 pairs are picked up automatically if the CSVs exist)

Teammate's grid is per-type aggregate only — its comparisons cannot be
bootstrapped here; request per-instance CSVs for those.
"""
import csv
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent.parent
N_BOOT = 10000
RNG = np.random.default_rng(0)


def boot(pairs):
    a = np.asarray(pairs)
    d = a[:, 0] - a[:, 1]
    obs = d.mean()
    idx = RNG.integers(0, len(d), size=(N_BOOT, len(d)))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    tail = (means <= 0).mean() if obs >= 0 else (means >= 0).mean()
    p = max(min(2 * tail, 1.0), 1.0 / N_BOOT)
    return len(d), a[:, 0].mean(), a[:, 1].mean(), obs, lo, hi, p


def report(name, x, y):
    common = sorted(set(x) & set(y))
    if len(common) < 10:
        print(f"{name}: SKIP (only {len(common)} paired ids)")
        return
    n, mx, my, obs, lo, hi, p = boot([(x[k], y[k]) for k in common])
    sig = " *" if p < 0.05 else ""
    print(f"{name}")
    print(f"  n={n}  A={mx:.3f} B={my:.3f} diff={obs:+.3f} "
          f"CI[{lo:+.3f},{hi:+.3f}] p={p:.4f}{sig}")


def lme_report_mrr(path):
    r = json.loads(Path(path).read_text())
    out = {}
    for i in r["perInstance"]:
        if "mrr" in i:
            out[i["question_id"]] = float(i["mrr"])
        else:
            rank = i.get("rank")
            out[i["question_id"]] = 1.0 / rank if rank else 0.0
    return out


def atant_report_mrr(path):
    r = json.loads(Path(path).read_text())
    return {f"{q['story_id']}_{q['question_id']}": float(q["mrr_strict"])
            for q in r["perQuestion"]}


def atant_csv_mrr(path):
    return {f"{row['story_id']}_{row['question_id']}": float(row["mrr_strict"])
            for row in csv.DictReader(open(path))}


L = REPO / "eval/results/openclaw_notes"
A = REPO / "eval/results/openclaw_atant"
P = REPO / "eval/results/paper_lexical"
FAKE = Path.home() / "openclaw-memory-bench/fakehome"

print("=== LongMemEval-S (session MRR), paired by question_id ===")
native = lme_report_mrr(FAKE / "longmemeval-report.json")
report("openclaw notes(gpt-oss) vs native",
       lme_report_mrr(L / "report_s_cleaned_gpt-oss_n500.json"), native)
report("openclaw notes(qwen3)   vs native",
       lme_report_mrr(L / "report_s_cleaned_qwen3-small_n500.json"), native)

print("\n=== ATANT core (strict MRR), paired by story+question ===")
at_native = atant_report_mrr(A / "report_core_native.json")
for m in ["gpt-oss", "qwen3-small", "gemma"]:
    report(f"openclaw notes({m}) vs native",
           atant_report_mrr(A / f"report_core_notes_{m}.json"), at_native)

tg = {v: atant_csv_mrr(P / f"atant_core_{v}_gpt-oss.csv")
      for v in ["basic", "stopwords", "tfidf"]}
report("TagGraph stopwords vs basic (gpt-oss)", tg["stopwords"], tg["basic"])
report("TagGraph tfidf vs stopwords (gpt-oss)", tg["tfidf"], tg["stopwords"])
report("TagGraph stopwords vs openclaw NATIVE", tg["stopwords"], at_native)

bm25_path = P / "bm25_atant_core_gpt-oss.csv"
if bm25_path.exists():
    bm = atant_csv_mrr(bm25_path)
    report("TagGraph tfidf vs BM25 (gpt-oss)", tg["tfidf"], bm)
