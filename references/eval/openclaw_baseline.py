"""Python reimplementation of OpenClaw `memory-core` methods, used as
the baseline against the 5W graph-memory plugin.

`extensions/memory-core` (TS) stores chat memory as Markdown files and
retrieves with: hybrid (embedding cosine + BM25) → MMR re-ranking →
temporal decay. We mirror the same algorithm in-process here so the
benchmark can compare:

  - **openclaw** : same .md storage, hybrid + MMR + temporal decay
  - **graph_memory (ours)** : 5W tags + ontology graph traversal

Same model, same questions, same input — the only variable is the
methods mechanism.

Caveats vs the TS version:
  - We don't reimplement the "dreaming" consolidation phase. memory-core
    runs that on a cron — at methods time it's a no-op for our eval.
  - FTS uses rank_bm25 (pure-Python) instead of SQLite FTS5. Identical
    BM25 ranking signal.
  - Embedding provider is sentence-transformers all-MiniLM-L6-v2 (cheap,
    runs on CPU). memory-core supports many providers; the algorithm is
    what matters, not which encoder.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import date as Date
from pathlib import Path
from typing import Any, List, Optional, Tuple


# ---------- config ----------

@dataclass
class HybridConfig:
    vector_weight: float = 0.6
    keyword_weight: float = 0.4
    pool_size: int = 50          # candidates pulled before MMR
    mmr_lambda: float = 0.5      # 1.0 = pure relevance, 0.0 = pure diversity
    temporal_half_life_days: float = 30.0
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"


# ---------- record ----------

@dataclass
class MemoryRecord:
    note_id: str          # filename, e.g. "sess_a_0.md"
    source_id: str        # original session_id (for Recall@k mapping)
    content: str
    date: Optional[Date] = None
    embedding: Optional[Any] = None  # numpy array, lazy-filled


# ---------- the store ----------

class OpenClawMemoryCore:
    """In-process version of memory-core's storage + methods.

    Lifecycle mirrors the production plugin:
      1. add(content, date, source_id) → write .md, embed, ready for search
      2. query(text, k)                → hybrid retrieve + MMR + decay
    """

    def __init__(self, notes_dir: Path, config: Optional[HybridConfig] = None):
        self.notes_dir = Path(notes_dir)
        self.notes_dir.mkdir(parents=True, exist_ok=True)
        self.cfg = config or HybridConfig()
        self._records: List[MemoryRecord] = []
        self._encoder = None  # lazy

    # ---- write ----

    def add(self, content: str, source_id: str, date: Optional[Date] = None) -> str:
        idx = len(self._records)
        note_id = f"{_safe(source_id)}_{idx}.md"
        path = self.notes_dir / note_id
        # Mirror memory-core's frontmatter-ish header so the on-disk
        # artifact is human-readable and ablation-friendly.
        header = f"<!-- source: {source_id} date: {date.isoformat() if date else 'n/a'} -->\n"
        path.write_text(header + content + "\n", encoding="utf-8")
        rec = MemoryRecord(note_id=note_id, source_id=source_id, content=content, date=date)
        self._records.append(rec)
        return note_id

    # ---- methods ----

    def query(self, text: str, k: int = 5) -> List[Tuple[MemoryRecord, float]]:
        if not self._records:
            return []
        # 1. score each record by hybrid (vector + bm25), w/ temporal decay
        vec_scores = self._vector_scores(text)
        kw_scores = self._bm25_scores(text)

        merged: List[Tuple[int, float]] = []  # (record_idx, score)
        for i in range(len(self._records)):
            s = self.cfg.vector_weight * vec_scores[i] + self.cfg.keyword_weight * kw_scores[i]
            s *= self._temporal_factor(self._records[i].date)
            merged.append((i, s))

        merged.sort(key=lambda t: t[1], reverse=True)
        pool = merged[: self.cfg.pool_size]

        # 2. MMR re-rank for diversity
        selected = self._mmr(pool, k=k)
        return [(self._records[i], s) for i, s in selected]

    # ---- internals ----

    def _ensure_encoder(self):
        if self._encoder is not None:
            return
        # Preferred path: sentence-transformers. On Colab it sometimes
        # conflicts with vllm's torch / triton / ffmpeg (torchaudio chain).
        # Fall back to a plain transformers encoder with mean-pooling, which
        # produces equivalent embeddings without those side imports.
        try:
            from sentence_transformers import SentenceTransformer  # lazy
            self._encoder = _STAdapter(SentenceTransformer(self.cfg.embedding_model))
            return
        except Exception as e:
            import logging
            logging.getLogger("openclaw_baseline").warning(
                "sentence-transformers unavailable (%s); falling back to "
                "transformers + mean-pooling.", e,
            )
        try:
            from transformers import AutoModel, AutoTokenizer  # lazy
            import torch  # lazy
        except ImportError as e:
            raise RuntimeError(
                "Neither sentence-transformers nor transformers is importable. "
                "Install at least: pip install transformers torch"
            ) from e
        tok = AutoTokenizer.from_pretrained(self.cfg.embedding_model)
        mdl = AutoModel.from_pretrained(self.cfg.embedding_model)
        mdl.eval()
        if torch.cuda.is_available():
            mdl = mdl.to("cuda")
        self._encoder = _HFEncoder(tok, mdl, torch)

    def _embed(self, texts: List[str]):
        self._ensure_encoder()
        return self._encoder.encode(texts)

    def _vector_scores(self, query: str) -> List[float]:
        # Lazy-fill any missing record embeddings, then cosine.
        missing = [i for i, r in enumerate(self._records) if r.embedding is None]
        if missing:
            embs = self._embed([self._records[i].content for i in missing])
            for j, i in enumerate(missing):
                self._records[i].embedding = embs[j]
        import numpy as np
        q = self._embed([query])[0]
        mat = np.stack([r.embedding for r in self._records])  # type: ignore[arg-type]
        # Embeddings are normalized → dot product == cosine.
        return (mat @ q).tolist()

    def _bm25_scores(self, query: str) -> List[float]:
        try:
            from rank_bm25 import BM25Okapi  # lazy
        except ImportError as e:
            raise RuntimeError(
                "rank_bm25 is required for the openclaw baseline. "
                "Install with: pip install rank-bm25"
            ) from e
        tokenized_corpus = [_tokenize(r.content) for r in self._records]
        bm25 = BM25Okapi(tokenized_corpus)
        raw = bm25.get_scores(_tokenize(query))
        # Normalize to [0, 1] so it's commensurate with cosine.
        m = max(raw) if len(raw) else 0.0
        return [(s / m) if m > 0 else 0.0 for s in raw]

    def _temporal_factor(self, d: Optional[Date]) -> float:
        if d is None or self.cfg.temporal_half_life_days <= 0:
            return 1.0
        days_old = max(0, (Date.today() - d).days)
        return 0.5 ** (days_old / self.cfg.temporal_half_life_days)

    def _mmr(self, pool: List[Tuple[int, float]], k: int) -> List[Tuple[int, float]]:
        """Standard MMR: arg max λ·rel - (1-λ)·max sim(d, S)."""
        if not pool:
            return []
        import numpy as np
        idxs = [i for i, _ in pool]
        rel = {i: s for i, s in pool}
        # Make sure embeddings exist for every candidate.
        for i in idxs:
            if self._records[i].embedding is None:
                emb = self._embed([self._records[i].content])[0]
                self._records[i].embedding = emb
        embs = {i: self._records[i].embedding for i in idxs}

        selected: List[int] = []
        remaining = set(idxs)
        lam = self.cfg.mmr_lambda
        while remaining and len(selected) < k:
            best_i, best_score = None, -math.inf
            for i in remaining:
                if not selected:
                    score = rel[i]
                else:
                    sim_to_selected = max(float(embs[i] @ embs[j]) for j in selected)
                    score = lam * rel[i] - (1 - lam) * sim_to_selected
                if score > best_score:
                    best_score, best_i = score, i
            assert best_i is not None
            selected.append(best_i)
            remaining.remove(best_i)
        return [(i, rel[i]) for i in selected]


# ---------- encoder adapters ----------

class _STAdapter:
    """Wraps sentence-transformers to share the .encode() shape with the HF fallback."""
    def __init__(self, st_model):
        self._m = st_model

    def encode(self, texts: List[str]):
        return self._m.encode(texts, normalize_embeddings=True, show_progress_bar=False)


class _HFEncoder:
    """Plain-transformers encoder with mean-pooling + L2 normalization. Used when
    sentence-transformers can't be imported (common on Colab when vllm is also
    installed)."""
    def __init__(self, tokenizer, model, torch_module):
        self.tok = tokenizer
        self.mdl = model
        self.torch = torch_module

    def encode(self, texts: List[str]):
        import numpy as np
        torch = self.torch
        device = next(self.mdl.parameters()).device
        with torch.no_grad():
            enc = self.tok(texts, padding=True, truncation=True, max_length=256,
                           return_tensors="pt").to(device)
            out = self.mdl(**enc).last_hidden_state  # (B, T, H)
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
            return pooled.cpu().numpy().astype(np.float32)


# ---------- helpers ----------

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+", re.UNICODE)


def _tokenize(text: str) -> List[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text or "")]


def _safe(s: str) -> str:
    return "".join(c for c in s if c.isalnum() or c in "-_") or "src"
