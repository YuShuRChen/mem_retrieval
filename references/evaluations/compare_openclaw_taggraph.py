"""Fold an openclaw notes-bench report.json and a TagGraph offline_eval CSV
into one markdown comparison table (overall + per question_type).

openclaw report stores recall as percentages (0-100); TagGraph CSV stores
per-row recall as fractions (0-1). We normalize both to fractions internally
and render percentages.
"""
import sys
import csv
import json
import argparse
from pathlib import Path
from typing import Dict


def summarize_taggraph_csv(path: Path) -> Dict[str, Dict[str, Dict[str, float]]]:
    with Path(path).open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    def agg(subset):
        n = len(subset)
        if n == 0:
            return {"recall@1": 0.0, "recall@5": 0.0, "MRR": 0.0}
        return {
            "recall@1": sum(float(r["recall_at_1"]) for r in subset) / n,
            "recall@5": sum(float(r["recall_at_5"]) for r in subset) / n,
            "MRR": sum(float(r["mrr"]) for r in subset) / n,
        }
    per_type: Dict[str, list] = {}
    for r in rows:
        per_type.setdefault(r["question_type"], []).append(r)
    return {
        "overall": agg(rows),
        "perType": {qt: agg(sub) for qt, sub in per_type.items()},
    }


def _oc(d: Dict, key: str) -> float:
    # openclaw stores 0-100 percentages for recall, raw MRR
    v = float(d.get(key, 0.0))
    return v / 100.0 if key.startswith("recall@") else v


def build_table(openclaw_report: Dict, taggraph: Dict) -> str:
    oc_overall = openclaw_report["overall"]
    oc_by_type = {row["label"]: row for row in openclaw_report.get("perType", [])}
    lines = [
        "| question_type | engine | recall@1 | recall@5 | MRR |",
        "|---|---|---|---|---|",
    ]

    def row(label: str, oc: Dict, tg: Dict):
        lines.append(
            f"| {label} | openclaw | {_oc(oc,'recall@1')*100:.1f} | "
            f"{_oc(oc,'recall@5')*100:.1f} | {_oc(oc,'MRR'):.3f} |"
        )
        lines.append(
            f"| {label} | TagGraph | {tg['recall@1']*100:.1f} | "
            f"{tg['recall@5']*100:.1f} | {tg['MRR']:.3f} |"
        )

    row("overall", oc_overall, taggraph["overall"])
    for qt in sorted(set(oc_by_type) | set(taggraph["perType"])):
        oc = oc_by_type.get(qt, {})
        tg = taggraph["perType"].get(qt, {"recall@1": 0.0, "recall@5": 0.0, "MRR": 0.0})
        row(qt, oc, tg)
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--openclaw-report", required=True)
    ap.add_argument("--taggraph-csv", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    report = json.loads(Path(args.openclaw_report).read_text(encoding="utf-8"))
    tg = summarize_taggraph_csv(Path(args.taggraph_csv))
    table = build_table(report, tg)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(table + "\n", encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()
