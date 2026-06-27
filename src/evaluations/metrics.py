"""Retrieval + answer + cost metrics for the graph-memory benchmark.

All functions are pure and stateless except for the Latency / TokenMeter
helpers, which are simple accumulators. No I/O, no LLM calls.
"""
from __future__ import annotations

import re
import string
import time
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional


# ---------- retrieval metrics ----------

def recall_at_k(retrieved: List[str], gold: Iterable[str], k: int) -> float:
    """Fraction of gold items that appear in the top-k retrieved list.

    `retrieved` is an ordered list of session_ids (best first). `gold` is
    the unordered set of session_ids that contain evidence for the answer.
    """
    gold_set = set(gold)
    if not gold_set:
        return 0.0
    topk = set(retrieved[:k])
    return len(topk & gold_set) / len(gold_set)


def precision_at_k(retrieved: List[str], gold: Iterable[str], k: int) -> float:
    gold_set = set(gold)
    if k <= 0:
        return 0.0
    topk = retrieved[:k]
    if not topk:
        return 0.0
    return sum(1 for r in topk if r in gold_set) / len(topk)


def mrr(retrieved: List[str], gold: Iterable[str]) -> float:
    """Reciprocal rank of the first gold item in the retrieved list."""
    gold_set = set(gold)
    for i, r in enumerate(retrieved, start=1):
        if r in gold_set:
            return 1.0 / i
    return 0.0


# ---------- answer metrics ----------

_PUNCT_TABLE = str.maketrans("", "", string.punctuation)


def _normalize_answer(s: str) -> str:
    s = str(s).lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = s.translate(_PUNCT_TABLE)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def exact_match(pred: str, gold: str) -> float:
    return float(_normalize_answer(pred) == _normalize_answer(gold))


def token_f1(pred: str, gold: str) -> float:
    """Word-level F1 (SQuAD-style). Cheap proxy for answer correctness.

    For a stricter signal, also run an LLM-judge — see eval/judge.py.
    """
    pred_toks = _normalize_answer(pred).split()
    gold_toks = _normalize_answer(gold).split()
    if not pred_toks or not gold_toks:
        return float(pred_toks == gold_toks)
    common = Counter(pred_toks) & Counter(gold_toks)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    p = overlap / len(pred_toks)
    r = overlap / len(gold_toks)
    return 2 * p * r / (p + r)


# ---------- cost / latency meters ----------

@dataclass
class LatencyMeter:
    """Accumulates per-stage wall-clock time across a run."""
    totals: Dict[str, float] = field(default_factory=dict)
    counts: Dict[str, int] = field(default_factory=dict)

    @contextmanager
    def stage(self, name: str):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            dt = time.perf_counter() - t0
            self.totals[name] = self.totals.get(name, 0.0) + dt
            self.counts[name] = self.counts.get(name, 0) + 1

    def avg(self, name: str) -> float:
        n = self.counts.get(name, 0)
        return self.totals.get(name, 0.0) / n if n else 0.0

    def as_dict(self) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for k, total in self.totals.items():
            out[f"latency_{k}_total_s"] = total
            out[f"latency_{k}_count"] = self.counts.get(k, 0)
            out[f"latency_{k}_avg_s"] = self.avg(k)
        return out


@dataclass
class TokenMeter:
    """Accumulates LLM token usage by stage."""
    prompt: Dict[str, int] = field(default_factory=dict)
    completion: Dict[str, int] = field(default_factory=dict)

    def add(self, stage: str, prompt_tokens: int, completion_tokens: int) -> None:
        self.prompt[stage] = self.prompt.get(stage, 0) + int(prompt_tokens)
        self.completion[stage] = self.completion.get(stage, 0) + int(completion_tokens)

    def total(self) -> int:
        return sum(self.prompt.values()) + sum(self.completion.values())

    def as_dict(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for stage, n in self.prompt.items():
            out[f"tokens_{stage}_prompt"] = n
        for stage, n in self.completion.items():
            out[f"tokens_{stage}_completion"] = n
        out["tokens_total"] = self.total()
        return out


# ---------- aggregate over many cases ----------

def aggregate(rows: List[Dict[str, float]], keys: Optional[List[str]] = None) -> Dict[str, float]:
    """Mean across rows for the given numeric keys (auto-detect if None)."""
    if not rows:
        return {}
    if keys is None:
        keys = [k for k, v in rows[0].items() if isinstance(v, (int, float))]
    out: Dict[str, float] = {}
    for k in keys:
        vals = [r[k] for r in rows if k in r and isinstance(r[k], (int, float))]
        out[k] = sum(vals) / len(vals) if vals else 0.0
    return out
