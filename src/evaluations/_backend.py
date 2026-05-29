"""Unified backend facade for the sweep scripts: ``openclaw`` | ``tag_graph``.

The six sweep scripts (corpus / temporal / natural_decay / type_breakdown /
type_natural / entity_disambiguation) are backend-agnostic: they drive a
store-shaped API and only swap which backend produced it. This module is the
single place that maps that API onto the two concrete implementations:

    backend = make_backend("tag_graph", llm="dummy")
    store   = backend.new_store(neutralize_temporal=True)
    backend.add(store, text, source_id=sid, date=d)
    n       = backend.n_records(store)
    ids     = backend.query(store, question, k=5, variant="combined")
    backend.set_record_date(store, idx, new_date)   # for the temporal sweep
    w       = backend.temporal_weight(offset_days)   # theoretical decay column

``backend.variants`` is the per-backend variant axis the scripts iterate:
  - tag_graph : graph_only / content_only / combined          (retrieval modes)
  - openclaw  : vector_only / bm25_only / hybrid_unweighted    (scoring mixes)

Imports are deliberately lazy: running the tag_graph backend must not require
``sentence-transformers`` (the openclaw embedding dependency) to be installed.
"""
from __future__ import annotations

import math
from datetime import date as Date
from pathlib import Path
from tempfile import mkdtemp
from typing import List, Optional


# --------------------------------------------------------------------------
# base
# --------------------------------------------------------------------------

class Backend:
    name: str = "base"
    variants: List[str] = []

    def new_store(self, *, neutralize_temporal: bool = False,
                  neutralize_mmr: bool = False, mmr_pool: Optional[int] = None):
        raise NotImplementedError

    def add(self, store, content: str, source_id: str, date: Optional[Date] = None) -> None:
        raise NotImplementedError

    def n_records(self, store) -> int:
        raise NotImplementedError

    def query(self, store, text: str, k: int = 5, variant: Optional[str] = None) -> List[str]:
        raise NotImplementedError

    def set_record_date(self, store, idx: int, date: Date) -> None:
        raise NotImplementedError

    def temporal_weight(self, offset_days: int) -> float:
        raise NotImplementedError


# --------------------------------------------------------------------------
# tag_graph
# --------------------------------------------------------------------------

class TagGraphBackend(Backend):
    """5W tags + ontology graph traversal (our method). No embeddings."""

    name = "tag_graph"
    # Single retrieval path (tag traversal + content overlap). No mode split.
    variants = ["combined"]

    def __init__(self, llm: str = "dummy"):
        from src.evaluations.tag_graph_adapter import make_tagger
        self._tagger = make_tagger(llm)

    def new_store(self, *, neutralize_temporal: bool = False,
                  neutralize_mmr: bool = False, mmr_pool: Optional[int] = None):
        # tag_graph has no MMR; recency is a ranking-only multiplier keyed on the
        # record date. The sweeps date everything today, so temporal is already
        # neutral — the kwargs are accepted for a uniform interface and ignored.
        from src.evaluations.tag_graph_adapter import TagGraphIndex
        return TagGraphIndex(self._tagger)

    def add(self, store, content: str, source_id: str, date: Optional[Date] = None) -> None:
        store.add(content, source_id=source_id, date=date)

    def n_records(self, store) -> int:
        return len(store._records)

    def query(self, store, text: str, k: int = 5, variant: Optional[str] = None) -> List[str]:
        # variant is accepted for interface symmetry but ignored: tag_graph
        # retrieves with the single tags+content path.
        return store.query(text, k=k)

    def set_record_date(self, store, idx: int, date: Date) -> None:
        store._records[idx].date = date
        store.mark_dirty()

    def temporal_weight(self, offset_days: int) -> float:
        # Gentle log decay, matching retrieval.py's recency_factor.
        return 1.0 / (1.0 + 0.1 * math.log(1.0 + max(0, offset_days)))


# --------------------------------------------------------------------------
# openclaw baseline
# --------------------------------------------------------------------------

# variant -> (vector_weight, keyword_weight). "unweighted" = equal mix.
_OPENCLAW_WEIGHTS = {
    "vector_only":       (1.0, 0.0),
    "bm25_only":         (0.0, 1.0),
    "hybrid_unweighted": (0.5, 0.5),
}


class OpenClawBackend(Backend):
    """In-process OpenClaw memory-core: hybrid (embedding + BM25) + MMR + decay."""

    name = "openclaw"
    variants = ["vector_only", "bm25_only", "hybrid_unweighted"]

    def __init__(self, llm: str = "dummy"):
        # llm is irrelevant to openclaw (no 5W extraction); accepted for symmetry.
        self._llm = llm

    def new_store(self, *, neutralize_temporal: bool = False,
                  neutralize_mmr: bool = False, mmr_pool: Optional[int] = None):
        from src.evaluations.openclaw_baseline import HybridConfig, OpenClawMemoryCore
        cfg = HybridConfig()
        if neutralize_temporal:
            cfg.temporal_half_life_days = float("inf")  # decay factor -> 1.0
        if neutralize_mmr:
            cfg.mmr_lambda = 1.0                         # pure relevance, no diversity
        if mmr_pool is not None:
            cfg.pool_size = mmr_pool
        return OpenClawMemoryCore(Path(mkdtemp(prefix="openclaw_")), config=cfg)

    def add(self, store, content: str, source_id: str, date: Optional[Date] = None) -> None:
        store.add(content, source_id=source_id, date=date)

    def n_records(self, store) -> int:
        return len(store._records)

    def query(self, store, text: str, k: int = 5, variant: Optional[str] = None) -> List[str]:
        cfg = store.cfg
        if variant is not None:
            if variant not in _OPENCLAW_WEIGHTS:
                raise ValueError(f"Unknown openclaw variant: {variant!r}")
            vw, kw = _OPENCLAW_WEIGHTS[variant]
            saved = (cfg.vector_weight, cfg.keyword_weight)
            cfg.vector_weight, cfg.keyword_weight = vw, kw
            try:
                hits = store.query(text, k=k)
            finally:
                cfg.vector_weight, cfg.keyword_weight = saved
        else:
            hits = store.query(text, k=k)
        seen, out = set(), []
        for rec, _score in hits:
            if rec.source_id not in seen:
                seen.add(rec.source_id)
                out.append(rec.source_id)
        return out

    def set_record_date(self, store, idx: int, date: Date) -> None:
        store._records[idx].date = date

    def temporal_weight(self, offset_days: int) -> float:
        # 30-day half-life, matching HybridConfig.temporal_half_life_days default.
        return 0.5 ** (offset_days / 30.0)


# --------------------------------------------------------------------------
# factory
# --------------------------------------------------------------------------

def make_backend(kind: str, llm: str = "dummy") -> Backend:
    """Build a sweep backend. ``kind`` ∈ {"openclaw", "tag_graph"}.

    ``llm`` selects the tag_graph 5W tagger (dummy | lmstudio | gemini | …) and
    is ignored by openclaw.
    """
    kind = (kind or "").lower()
    if kind == "tag_graph":
        return TagGraphBackend(llm=llm)
    if kind == "openclaw":
        return OpenClawBackend(llm=llm)
    raise ValueError(f"Unknown backend: {kind!r} (expected 'openclaw' or 'tag_graph')")
