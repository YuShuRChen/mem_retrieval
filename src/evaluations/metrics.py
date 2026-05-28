"""Retrieval metrics for the tag_graph benchmark.

Ported from the openclaw_mem eval harness (retrieval portion only) so the
two benchmarks compute recall@k / MRR identically. All functions are pure.
"""
from __future__ import annotations

from typing import Iterable, List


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
