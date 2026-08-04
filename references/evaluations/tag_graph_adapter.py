"""Benchmark adapter around our own TAG_GRAPH (`src.methods.tag_graph`).

The openclaw baseline harness drove `OpenClawMemoryCore.add()/.query()`, where
ingestion was just "embed the raw text". tag_graph is different: a session must
first be distilled into 5W tags, and retrieval walks a tag→topic→file graph
(plus a content-overlap safety net). This module exposes an openclaw-shaped
`TagGraphIndex` so the six sweep scripts can treat tag_graph as a drop-in store:

    idx = TagGraphIndex(make_tagger("dummy"))
    idx.add(text, source_id=sid, date=d)
    retrieved_source_ids = idx.query(question, k=5, mode="combined")

Design notes
------------
* tag_graph has **no embeddings**, so rebuilding the whole graph after adds is
  cheap — `query()` lazily rebuilds when records changed (a `_dirty` flag).
* Notes are built directly via `GraphEngine.build(notes, ontology)` rather than
  `TagGraph.remember()`, which re-reads every file from disk and rebuilds on
  *every* call (O(n²) over a sweep). `build()` assumes every note tag already
  exists in the ontology, so we accumulate an ontology covering all tags first.
* `Note.path` is set to the LongMemEval `source_id`, so retrieved hit paths map
  straight back to session_ids for recall@k / MRR.
* `mode` ∈ {"combined","graph_only","content_only"} is tag_graph's analogue of
  the baseline's hybrid / bm25 / vector variants (see retrieval.retrieve).

5W tagging source is pluggable via `make_tagger`:
  - "dummy"  : offline deterministic heuristic (no API key, runs anywhere).
  - "gemini" : real LLM extraction via src.llm.gemini (needs GEMINI_API_KEY).
  - "openai" : wired but src/llm/openai.py ships commented-out (raises).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.request
from collections import Counter
from dataclasses import dataclass, field
from datetime import date as Date
from pathlib import Path
from typing import Dict, List, Optional, Protocol

from src.llm.base import LLMResponse
from src.methods.tag_graph.canonical import CATEGORIES, format_tag, normalize_tag
from src.methods.tag_graph.graph import GraphEngine, OntologyGraph
from src.methods.tag_graph.models import FiveWs, NA, Note
from src.methods.tag_graph.prompts import format_extraction_prompt, format_response


# --------------------------------------------------------------------------
# Taggers: text -> {category: [raw values]}
# --------------------------------------------------------------------------

class Tagger(Protocol):
    name: str
    def tag(self, text: str) -> Dict[str, List[str]]: ...


_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "have", "has", "had", "was",
    "were", "are", "you", "your", "yours", "they", "them", "their", "would",
    "could", "should", "about", "from", "what", "when", "where", "which", "who",
    "whom", "into", "than", "then", "there", "here", "been", "being", "will",
    "just", "like", "want", "need", "really", "going", "user", "assistant",
    "some", "more", "most", "much", "many", "very", "also", "because", "but",
    "not", "can", "did", "does", "doing", "done", "get", "got", "out", "all",
    "any", "how", "why", "its", "it's", "i'm", "i've", "we're", "don't",
}
_FIRST_PERSON = re.compile(r"\b(i|me|my|mine|we|our|ours|i'm|i've|we've|we're)\b")
_WORD = re.compile(r"[a-z][a-z0-9_]{3,}")
_ISO_DATE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")


class HeuristicTagger:
    """Offline, deterministic, per-session 5W tagger.

    Crude by design: ``what`` = the session's most salient content words, so
    the tag leaves line up with words a paraphrased question is likely to
    share — giving the graph-traversal path something to fire on without an
    LLM. (With dummy tags the graph and content paths overlap heavily; real
    semantic 5W from an LLM is what makes them diverge.)
    """

    name = "dummy"

    def __init__(self, top_what: int = 4):
        self.top_what = top_what

    def tag(self, text: str) -> Dict[str, List[str]]:
        low = text.lower()
        out: Dict[str, List[str]] = {c: [] for c in CATEGORIES}

        if _FIRST_PERSON.search(low):
            out["who"].append("me")

        freq = Counter(w for w in _WORD.findall(low) if w not in _STOPWORDS)
        out["what"] = [w for w, _ in freq.most_common(self.top_what)]

        m = _ISO_DATE.search(text)
        if m:
            out["when"].append(m.group(1))
        return out


class LLMTagger:
    """Real-LLM 5W extraction reusing tag_graph's own ingest prompt/parser.

    Calls a ``client.generate(prompt)`` (gemini/openai/LM Studio shim), then
    parses with tag_graph.prompts.format_response — i.e. the exact path
    TagGraph.remember() uses in production.

    ``max_chars`` truncates the session text before prompting: generation
    throughput dominates latency, and a shorter input also yields a shorter
    summary, so capping it keeps per-call cost bounded on long sessions.
    """

    def __init__(self, client, name: str = "llm", max_chars: int = 3000):
        self.client = client
        self.name = name
        self.max_chars = max_chars

    def tag(self, text: str) -> Dict[str, List[str]]:
        if self.max_chars and len(text) > self.max_chars:
            text = text[: self.max_chars]
        prompt = format_extraction_prompt(text, tags=[])
        try:
            resp = self.client.generate(prompt)
            pairs, _summary = format_response(resp.text)
        except Exception:
            # A flaky/failed extraction must not abort a multi-hour sweep; an
            # empty tag set just means that session relies on content overlap.
            return {c: [] for c in CATEGORIES}
        out: Dict[str, List[str]] = {c: [] for c in CATEGORIES}
        for cat, val in pairs:
            if cat in out:
                out[cat].append(val)
        return out


class _OpenAICompatClient:
    """Minimal OpenAI-compatible /chat/completions client (stdlib only).

    Works against LM Studio's local server (and any OpenAI-compatible host).
    Kept dependency-free so it runs without the `openai` package installed.
    """

    def __init__(self, base_url: str, model: str, max_tokens: int = 256,
                 timeout: float = 240.0, api_key: str = "lm-studio"):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.api_key = api_key

    def generate(self, prompt: str) -> LLMResponse:
        body = json.dumps({
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": self.max_tokens,
        }).encode("utf-8")
        req = urllib.request.Request(
            self.url, data=body,
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.api_key}"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            resp = json.loads(r.read().decode("utf-8"))
        text = resp["choices"][0]["message"]["content"]
        return LLMResponse(prompt=prompt, text=text)


class CachingTagger:
    """Persistent disk cache around any tagger, keyed by sha1(name + text).

    Tagging is the only expensive step and the six scripts re-encounter the
    same session across cases/sizes/reruns — caching makes all of that free.
    One small JSON per session keeps it append-only and safe for sequential
    runs; delete the cache dir to force re-tagging.
    """

    def __init__(self, inner, cache_dir: str):
        self.inner = inner
        self.name = inner.name
        self.dir = Path(cache_dir)
        self.dir.mkdir(parents=True, exist_ok=True)

    def tag(self, text: str) -> Dict[str, List[str]]:
        h = hashlib.sha1(f"{self.name}\x00{text}".encode("utf-8")).hexdigest()
        f = self.dir / f"{h}.json"
        if f.exists():
            try:
                cached = json.loads(f.read_text(encoding="utf-8"))
                # Only honour a cache hit if it actually extracted something.
                # An all-empty 5W is usually a transient failure (timeout /
                # truncated-at-max_tokens / unparseable output), so treat it as
                # a miss and re-extract — re-runs then only retry the empties
                # while non-empty sessions stay cache hits.
                if any(cached.get(c) for c in CATEGORIES):
                    return cached
            except Exception:
                pass
        out = self.inner.tag(text)
        try:
            f.write_text(json.dumps(out), encoding="utf-8")
        except Exception:
            pass
        return out


_CACHE_DIR = os.environ.get("TAG_CACHE_DIR", str(Path(__file__).resolve().parent.parent / ".eval_out" / "tagcache"))


def make_tagger(kind: str) -> Tagger:
    """Build a 5W tagger.

    - "dummy"            : offline heuristic (no cache needed — instant).
    - "lmstudio"         : LM Studio local OpenAI-compatible server (cached).
    - "gemini" / "openai": cloud LLMs (cached).

    LLM taggers are wrapped in CachingTagger so a session is only ever
    extracted once across all scripts and reruns. Env overrides:
      LMSTUDIO_BASE_URL (default http://localhost:1234/v1)
      LMSTUDIO_MODEL    (default qwen2.5-coder-7b-instruct)
      LMSTUDIO_MAX_TOKENS (default 256)
      TAG_CACHE_DIR     (default <repo>/.eval_out/tagcache)
    """
    kind = (kind or "dummy").lower()
    if kind == "dummy":
        return HeuristicTagger()
    if kind == "lmstudio":
        base = os.environ.get("LMSTUDIO_BASE_URL", "http://localhost:1234/v1")
        model = os.environ.get("LMSTUDIO_MODEL", "qwen2.5-coder-7b-instruct")
        max_tokens = int(os.environ.get("LMSTUDIO_MAX_TOKENS", "256"))
        client = _OpenAICompatClient(base, model, max_tokens=max_tokens)
        return CachingTagger(LLMTagger(client, name=f"lmstudio:{model}"), _CACHE_DIR)
    if kind == "gemini":
        from src.llm.gemini import Gemini
        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise RuntimeError(
                "--llm gemini needs GEMINI_API_KEY (or GOOGLE_API_KEY) in the environment."
            )
        model = os.environ.get("GEMINI_MODEL", "gemini-pro")
        return CachingTagger(LLMTagger(Gemini(api_key=key, model_name=model), name=f"gemini:{model}"), _CACHE_DIR)
    if kind == "openai":
        raise RuntimeError(
            "--llm openai is not available: src/llm/openai.py is commented out. "
            "Uncomment OpenAILikeClient and install `openai`, or use --llm dummy/lmstudio/gemini."
        )
    raise ValueError(f"Unknown --llm tagger: {kind!r}")


# --------------------------------------------------------------------------
# The index
# --------------------------------------------------------------------------

@dataclass
class _Record:
    source_id: str
    content: str
    date: Optional[Date]
    fws: FiveWs
    tags: List[str] = field(default_factory=list)


class TagGraphIndex:
    """openclaw-shaped facade over GraphEngine for the benchmark scripts."""

    def __init__(self, tagger: Tagger):
        self.tagger = tagger
        self._records: List[_Record] = []
        # Tagging is the only (potentially) expensive step; cache by source_id
        # so re-adding the same session across sweep sizes never re-tags it.
        self._tag_cache: Dict[str, tuple] = {}
        self._engine: Optional[GraphEngine] = None
        self._dirty = True

    # ---- write ----

    def add(self, content: str, source_id: str, date: Optional[Date] = None) -> None:
        if source_id not in self._tag_cache:
            raw = self.tagger.tag(content) or {}
            fdict: Dict[str, List[str]] = {c: [] for c in CATEGORIES}
            # (category, value) pairs — the shape GraphEngine.build expects
            # (`for cat, tag in note.tags`), with value resolvable in the ontology.
            formatted: List[tuple] = []
            for cat in CATEGORIES:
                seen = set()
                for v in raw.get(cat, []) or []:
                    try:
                        nv = normalize_tag(v)
                    except ValueError:
                        continue
                    if not nv or nv == NA or nv in seen:
                        continue
                    seen.add(nv)
                    fdict[cat].append(nv)
                    formatted.append((cat, nv))
            fws = FiveWs(**{c: (fdict[c] if fdict[c] else [NA]) for c in CATEGORIES})
            self._tag_cache[source_id] = (fws, formatted)
        fws, formatted = self._tag_cache[source_id]
        self._records.append(_Record(source_id, content, date, fws, list(formatted)))
        self._dirty = True

    def mark_dirty(self) -> None:
        """Call after mutating record dates so the next query rebuilds."""
        self._dirty = True

    # ---- read ----

    def _build_engine(self) -> GraphEngine:
        onto = OntologyGraph()
        for rec in self._records:
            for cat in CATEGORIES:
                for v in getattr(rec.fws, cat):
                    if v and v != NA:
                        onto.add_tag(v)
        notes = [
            Note(
                path=rec.source_id,
                date=rec.date if rec.date is not None else Date.today(),
                content=rec.content,
                tags=rec.tags,
                five_ws=rec.fws,
                extra_tags=[],
            )
            for rec in self._records
        ]
        engine = GraphEngine()
        engine.build(notes, onto.to_markdown())
        return engine

    def _ensure_engine(self) -> GraphEngine:
        if self._dirty or self._engine is None:
            self._engine = self._build_engine()
            self._dirty = False
        return self._engine

    def query(self, text: str, k: int = 5) -> List[str]:
        """Return retrieved source_ids (best first, de-duplicated)."""
        if not self._records:
            return []
        engine = self._ensure_engine()
        hits = engine.search(text, k=k)
        seen, out = set(), []
        for h in hits:
            if h.path not in seen:
                out.append(h.path)
                seen.add(h.path)
        return out
