"""Reciprocal Rank Fusion of TagGraph's lexical ranking with a dense ranking.

RRF uses rank position only (never the raw scores), so the incompatible
lexical-vs-cosine scales need no calibration. Both search helpers return
List[RetrievalHit] so offline_eval's existing session-level scoring consumes
them unchanged.
"""
from typing import Dict, List

from .models import RetrievalHit


def rrf_fuse(rankings: List[List[str]], k_rrf: int = 60) -> Dict[str, float]:
    scores: Dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k_rrf + rank)
    return scores


def dense_search(dense_scorer, query: str, k: int, depth: int = 200) -> List[RetrievalHit]:
    ranked = dense_scorer.rank(query)[:depth]
    n = len(ranked)
    return [RetrievalHit(path=p, score=float(n - i)) for i, p in enumerate(ranked)][:k]


def hybrid_search(engine, dense_scorer, query: str, k: int,
                  depth: int = 200, k_rrf: int = 60) -> List[RetrievalHit]:
    lexical_ranking = [h.path for h in engine.search(query, k=depth)]
    dense_ranking = dense_scorer.rank(query)[:depth]
    fused = rrf_fuse([lexical_ranking, dense_ranking], k_rrf=k_rrf)
    ordered = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)
    return [RetrievalHit(path=p, score=s) for p, s in ordered[:k]]
