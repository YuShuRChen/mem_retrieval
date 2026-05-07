"""LLM-as-judge correctness scorer.

LongMemEval (and most long-horizon memory benchmarks) use an LLM judge as
the headline answer-quality metric — token-level F1 and exact-match are
too brittle for free-form answers. This module wraps any LLMClient
(usually a stronger model than the one being evaluated) into a binary
correct / incorrect verdict per (question, gold, predicted) triple.

Usage:

    from eval.judge import judge_rows, build_judge_client
    rows = judge_rows(rows, build_judge_client(model='gpt-4o-mini'))
    # rows[i]['judge_correct'] is now 0 or 1
"""
from __future__ import annotations

import json
import logging
import re
from typing import Dict, Iterable, List, Optional

from .llm_client import LLMClient, build_client

log = logging.getLogger("eval.judge")

JUDGE_PROMPT = """You are an impartial judge. You are given a question, a
gold (reference) answer, and a predicted answer. Decide whether the
predicted answer is factually correct *with respect to the gold answer*.

Rules:
- Wording, phrasing, and order can differ — judge by meaning, not surface form.
- A predicted answer that contains the gold fact plus extra unrelated
  content is still correct.
- "I don't know" or empty predictions are incorrect.
- If the predicted answer contradicts the gold, it is incorrect.

Question: {question}
Gold answer: {gold}
Predicted answer: {pred}

Reply with strict JSON only:
{{"correct": true|false, "reason": "<one short sentence>"}}
"""


def judge_one(
    judge: LLMClient,
    question: str,
    gold: str,
    pred: str,
    max_tokens: int = 128,
) -> Dict[str, object]:
    prompt = JUDGE_PROMPT.format(question=question, gold=gold, pred=pred or "(empty)")
    resp = judge.generate(prompt, max_tokens=max_tokens, temperature=0.0)
    parsed = _extract_json(resp.text)
    correct = bool(parsed.get("correct", False)) if parsed else False
    return {
        "judge_correct": int(correct),
        "judge_reason": (parsed or {}).get("reason", "") if isinstance(parsed, dict) else "",
        "judge_prompt_tokens": resp.prompt_tokens,
        "judge_completion_tokens": resp.completion_tokens,
    }


def judge_rows(
    rows: List[Dict[str, object]],
    judge: LLMClient,
    progress: bool = True,
) -> List[Dict[str, object]]:
    """Mutate rows in place by adding judge_* fields. Returns the list."""
    iterator: Iterable = rows
    if progress:
        try:
            from tqdm import tqdm  # type: ignore
            iterator = tqdm(rows, desc=f"judge[{judge.name}]")
        except ImportError:
            pass

    for row in iterator:
        question = str(row.get("question") or row.get("question_id") or "")
        gold = str(row.get("gold", ""))
        pred = str(row.get("predicted", ""))
        if not gold or not pred:
            row.update({"judge_correct": 0, "judge_reason": "missing pred or gold",
                        "judge_prompt_tokens": 0, "judge_completion_tokens": 0})
            continue
        try:
            row.update(judge_one(judge, question, gold, pred))
        except Exception as e:
            log.exception("judge failed for row %s", row.get("question_id"))
            row.update({"judge_correct": 0, "judge_reason": f"error: {e}",
                        "judge_prompt_tokens": 0, "judge_completion_tokens": 0})
    return rows


def build_judge_client(
    backend: str = "openai",
    model: str = "gpt-4o-mini",
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
) -> LLMClient:
    """Sensible default: a stronger model than the one being evaluated.

    Pass `backend='vllm'` to judge with a local model when you can't hit
    a hosted API."""
    if backend == "openai":
        return build_client("openai", model=model, base_url=base_url, api_key=api_key)
    if backend == "vllm":
        return build_client("vllm", model=model)
    if backend == "dummy":
        return build_client("dummy")
    raise ValueError(f"unknown judge backend: {backend}")


# ---------- helpers ----------

_JSON = re.compile(r"\{[^{}]*\}", re.DOTALL)


def _extract_json(text: str) -> Optional[Dict[str, object]]:
    if not text:
        return None
    try:
        return json.loads(text)
    except Exception:
        pass
    m = _JSON.search(text)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


# ---------- CLI ----------

def _main() -> int:
    """`python -m eval.judge --csv results.csv --backend openai --model gpt-4o-mini`"""
    import argparse
    import csv
    from pathlib import Path

    p = argparse.ArgumentParser(description="LLM-as-judge over a results CSV.")
    p.add_argument("--csv", required=True, help="results CSV produced by run_experiment.py")
    p.add_argument("--questions", default=None,
                   help="optional path to dataset JSON, used to fill in 'question' if missing")
    p.add_argument("--backend", default="openai", choices=["openai", "vllm", "dummy"])
    p.add_argument("--model", default="gpt-4o-mini")
    p.add_argument("--output", default=None, help="output CSV (default: overwrite input)")
    args = p.parse_args()

    rows = list(csv.DictReader(open(args.csv, encoding="utf-8")))

    # Backfill the `question` column from the dataset if the runner CSV
    # didn't include it.
    if args.questions:
        from .longmemeval_loader import load_dataset
        qmap = {c.question_id: c.question for c in load_dataset(args.questions)}
        for r in rows:
            if not r.get("question"):
                r["question"] = qmap.get(r.get("question_id", ""), "")

    judge = build_judge_client(backend=args.backend, model=args.model)
    judge_rows(rows, judge)

    n = len(rows)
    correct = sum(int(r.get("judge_correct", 0)) for r in rows)
    print(f"\nLLM-judge accuracy: {correct}/{n} = {correct / n:.3f}" if n else "no rows")

    out = Path(args.output or args.csv)
    keys: List[str] = []
    seen = set()
    for r in rows:
        for k in r:
            if k not in seen:
                seen.add(k); keys.append(k)
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
