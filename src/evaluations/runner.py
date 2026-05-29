"""Per-case eval pipeline.

Given a TestCase, runs the chosen `system` end-to-end:
  1. reset memory store
  2. ingest each session (extract 5W via LLM, write through orchestrator)
  3. retrieve top-k for the question
  4. ask the LLM to answer using the retrieved context
  5. compute metrics + return a flat result row

The runner imports MemoryOrchestrator directly (in-process) rather than
calling the FastAPI service over HTTP — avoids needing uvicorn running
on Colab and keeps latency measurements clean.
"""
from __future__ import annotations

import json
import logging
import shutil
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

# Make sibling modules importable when run as `python -m eval.run_experiment`.
_HERE = Path(__file__).resolve().parent
_SVC = _HERE.parent
if str(_SVC) not in sys.path:
    sys.path.insert(0, str(_SVC))

from .graph_memory.memory_orchestrator import MemoryOrchestrator  # noqa: E402

from .llm_client import LLMClient  # noqa: E402
from .longmemeval_loader import Session, TestCase  # noqa: E402
from .metrics import (  # noqa: E402
    LatencyMeter,
    TokenMeter,
    exact_match,
    mrr,
    precision_at_k,
    recall_at_k,
    token_f1,
)

log = logging.getLogger("eval.runner")


# ---------- config ----------

@dataclass
class RunnerConfig:
    system: str = "graph_memory"     # graph_memory | openclaw | no_memory | full_history
    k: int = 5                       # methods top-k
    answer_max_tokens: int = 256
    extract_max_tokens: int = 384
    # ingest granularity: "turn" → one /remember per user turn; "session"
    # → one /remember per whole session (cheaper, fewer LLM calls).
    ingest_granularity: str = "session"
    # cap context fed to the answer LLM (in chars), to avoid blowing the
    # window on long retrievals
    answer_context_char_limit: int = 6000
    # full_history baseline: cap on chars passed straight to the LLM
    full_history_char_limit: int = 12000


# ---------- trace ----------

@dataclass
class IngestEvent:
    """One chunk written to memory."""
    session_id: str
    session_date: str
    chunk: str
    extraction_prompt: Optional[str] = None     # graph_memory only
    extraction_raw: Optional[str] = None        # graph_memory only — LLM's raw 5W output
    extracted_5w: Optional[Dict[str, Any]] = None  # parsed
    note_id: Optional[str] = None               # filename actually written


@dataclass
class RetrievalHitTrace:
    note_id: str
    session_id: str
    score: float
    matched_tags: List[str] = field(default_factory=list)
    expansion: List[str] = field(default_factory=list)
    reason: str = ""


@dataclass
class Trace:
    """Full audit trail of one TestCase. Written to JSON if --trace-dir set."""
    question_id: str = ""
    question: str = ""
    question_type: str = ""
    gold: str = ""
    system: str = ""
    ingested: List[IngestEvent] = field(default_factory=list)
    retrieved: List[RetrievalHitTrace] = field(default_factory=list)
    retrieved_session_ids: List[str] = field(default_factory=list)
    answer_context: str = ""
    answer_prompt: str = ""
    answer_raw: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------- result ----------

@dataclass
class CaseResult:
    question_id: str
    question_type: str
    question: str
    system: str
    predicted: str
    gold: str
    retrieved_session_ids: List[str] = field(default_factory=list)
    metrics: Dict[str, float] = field(default_factory=dict)
    latency: Dict[str, float] = field(default_factory=dict)
    tokens: Dict[str, int] = field(default_factory=dict)
    error: Optional[str] = None

    def as_row(self) -> Dict[str, object]:
        row: Dict[str, object] = {
            "question_id": self.question_id,
            "question_type": self.question_type,
            "question": self.question,
            "system": self.system,
            "predicted": self.predicted,
            "gold": self.gold,
            "retrieved_session_ids": "|".join(self.retrieved_session_ids),
            "error": self.error or "",
        }
        row.update(self.metrics)
        row.update(self.latency)
        row.update(self.tokens)
        return row


# ---------- main entry point ----------

def run_case(
    case: TestCase,
    llm: LLMClient,
    cfg: RunnerConfig,
    notes_root: Path,
    trace: Optional[Trace] = None,
) -> CaseResult:
    """Run one TestCase end-to-end. Caller is responsible for choosing a
    fresh `notes_root` per case (the runner will wipe it).

    If `trace` is provided, every step (ingestion, extraction, methods,
    answer prompt + raw output) is written into it for later inspection.
    """

    latency = LatencyMeter()
    tokens = TokenMeter()
    if trace is not None:
        trace.question_id = case.question_id
        trace.question = case.question
        trace.question_type = case.question_type
        trace.gold = case.gold_answer
        trace.system = cfg.system

    if cfg.system == "no_memory":
        return _run_no_memory(case, llm, cfg, latency, tokens, trace)
    if cfg.system == "full_history":
        return _run_full_history(case, llm, cfg, latency, tokens, trace)
    if cfg.system == "openclaw":
        return _run_openclaw_baseline(case, llm, cfg, notes_root, latency, tokens, trace)
    if cfg.system == "graph_memory":
        return _run_graph_memory(case, llm, cfg, notes_root, latency, tokens, trace)
    raise ValueError(f"unknown system: {cfg.system}")


# ---------- baseline: no memory ----------

def _run_no_memory(case, llm, cfg, latency, tokens, trace=None) -> CaseResult:
    with latency.stage("answer"):
        resp = llm.answer(case.question, context="", max_tokens=cfg.answer_max_tokens)
    tokens.add("answer", resp.prompt_tokens, resp.completion_tokens)
    if trace is not None:
        trace.answer_prompt = resp.prompt or ""
        trace.answer_raw = resp.text
    return _finalize(case, "no_memory", resp.text, retrieved=[], latency=latency, tokens=tokens)


# ---------- baseline: dump full history ----------

def _run_full_history(case, llm, cfg, latency, tokens, trace=None) -> CaseResult:
    parts: List[str] = []
    for s in case.sessions:
        parts.append(f"### Session {s.session_id} ({s.date})\n{s.as_text()}")
    ctx = "\n\n".join(parts)[: cfg.full_history_char_limit]
    with latency.stage("answer"):
        resp = llm.answer(case.question, context=ctx, max_tokens=cfg.answer_max_tokens)
    tokens.add("answer", resp.prompt_tokens, resp.completion_tokens)
    retrieved = [s.session_id for s in case.sessions]
    if trace is not None:
        trace.answer_context = ctx
        trace.answer_prompt = resp.prompt or ""
        trace.answer_raw = resp.text
        trace.retrieved_session_ids = retrieved
    return _finalize(case, "full_history", resp.text, retrieved=retrieved, latency=latency, tokens=tokens)


# ---------- baseline: openclaw memory-core (hybrid + MMR + decay) ----------

def _run_openclaw_baseline(
    case: TestCase,
    llm: LLMClient,
    cfg: RunnerConfig,
    notes_root: Path,
    latency: LatencyMeter,
    tokens: TokenMeter,
    trace: Optional[Trace] = None,
) -> CaseResult:
    from .openclaw_baseline import HybridConfig, OpenClawMemoryCore  # lazy

    notes_dir = notes_root / "notes_openclaw"
    if notes_dir.exists():
        shutil.rmtree(notes_dir)
    notes_dir.mkdir(parents=True, exist_ok=True)

    store = OpenClawMemoryCore(notes_dir, HybridConfig())

    note_to_session: Dict[str, str] = {}
    for session in case.sessions:
        chunks = _chunk_session(session, cfg.ingest_granularity)
        d = _parse_date(session.date)
        for chunk in chunks:
            with latency.stage("remember"):
                note_id = store.add(chunk, source_id=session.session_id, date=d)
            note_to_session[note_id] = session.session_id
            if trace is not None:
                trace.ingested.append(IngestEvent(
                    session_id=session.session_id,
                    session_date=session.date,
                    chunk=chunk,
                    note_id=note_id,
                ))

    with latency.stage("retrieve"):
        hits = store.query(case.question, k=cfg.k)

    retrieved_session_ids: List[str] = []
    seen: Set[str] = set()
    context_parts: List[str] = []
    for rec, score in hits:
        sid = note_to_session.get(rec.note_id, rec.source_id)
        if sid not in seen:
            retrieved_session_ids.append(sid)
            seen.add(sid)
        context_parts.append(f"### {rec.note_id}\n{rec.content.strip()}")
        if trace is not None:
            trace.retrieved.append(RetrievalHitTrace(
                note_id=rec.note_id, session_id=sid, score=float(score),
                reason="hybrid embedding+BM25 + MMR + temporal decay",
            ))
    context = "\n\n".join(context_parts)[: cfg.answer_context_char_limit]

    with latency.stage("answer"):
        resp = llm.answer(case.question, context=context, max_tokens=cfg.answer_max_tokens)
    tokens.add("answer", resp.prompt_tokens, resp.completion_tokens)

    if trace is not None:
        trace.answer_context = context
        trace.answer_prompt = resp.prompt or ""
        trace.answer_raw = resp.text
        trace.retrieved_session_ids = retrieved_session_ids

    return _finalize(case, "openclaw", resp.text, retrieved=retrieved_session_ids,
                     latency=latency, tokens=tokens)


def _parse_date(s: str):
    from datetime import date
    if not s:
        return None
    try:
        y, m, d = s.split("-")[:3]
        return date(int(y), int(m), int(d))
    except Exception:
        return None


# ---------- main system: graph-memory ----------

def _run_graph_memory(
    case: TestCase,
    llm: LLMClient,
    cfg: RunnerConfig,
    notes_root: Path,
    latency: LatencyMeter,
    tokens: TokenMeter,
    trace: Optional[Trace] = None,
) -> CaseResult:
    notes_dir = notes_root / "notes"
    ontology_path = notes_root / "ontology.md"
    _reset_memory_dir(notes_root)

    orch = MemoryOrchestrator(notes_dir, ontology_path)

    # Map each created note filename → originating session_id, so we can
    # turn methods hits back into session_ids for Recall@k / MRR.
    note_to_session: Dict[str, str] = {}

    for session in case.sessions:
        chunks = _chunk_session(session, cfg.ingest_granularity)
        for chunk_text in chunks:
            extraction_prompt = orch.get_extraction_prompt(chunk_text)
            with latency.stage("extract"):
                data, ext_resp = llm.extract_5w(extraction_prompt, max_tokens=cfg.extract_max_tokens)
            tokens.add("extract", ext_resp.prompt_tokens, ext_resp.completion_tokens)

            # Override `when` with the session's known date so methods's
            # temporal weighting reflects ground-truth ordering.
            if session.date:
                data["when"] = [session.date]
            data.setdefault("summary", chunk_text[:200])

            before = _list_md(notes_dir)
            with latency.stage("remember"):
                try:
                    orch.remember(data)
                except Exception as e:
                    log.warning("remember failed for %s: %s", case.question_id, e)
                    if trace is not None:
                        trace.ingested.append(IngestEvent(
                            session_id=session.session_id, session_date=session.date,
                            chunk=chunk_text, extraction_prompt=extraction_prompt,
                            extraction_raw=ext_resp.text, extracted_5w=data,
                            note_id=f"<remember-failed: {e}>",
                        ))
                    continue
            after = _list_md(notes_dir)
            new_files = after - before
            note_id = next(iter(new_files), None)
            for new_file in new_files:
                note_to_session[new_file] = session.session_id
            if trace is not None:
                trace.ingested.append(IngestEvent(
                    session_id=session.session_id, session_date=session.date,
                    chunk=chunk_text, extraction_prompt=extraction_prompt,
                    extraction_raw=ext_resp.text, extracted_5w=data,
                    note_id=note_id,
                ))

    # Retrieve
    with latency.stage("retrieve"):
        hits = orch.query(case.question, k=cfg.k)

    retrieved_session_ids: List[str] = []
    seen: Set[str] = set()
    for h in hits:
        sid = note_to_session.get(h.path)
        if sid and sid not in seen:
            retrieved_session_ids.append(sid)
            seen.add(sid)
        if trace is not None:
            trace.retrieved.append(RetrievalHitTrace(
                note_id=h.path, session_id=sid or "<unmapped>",
                score=float(h.score),
                matched_tags=list(h.matched_tags or []),
                expansion=list(h.expansion or []),
                reason=h.comment or "",
            ))

    # Build context for the answer LLM
    context_parts: List[str] = []
    kg = orch.engine.kg
    for h in hits:
        if h.path in kg.nodes:
            content = (kg.nodes[h.path].get("content") or "").strip()
            context_parts.append(f"### {h.path}\n{content}")
    context = "\n\n".join(context_parts)[: cfg.answer_context_char_limit]

    with latency.stage("answer"):
        ans_resp = llm.answer(case.question, context=context, max_tokens=cfg.answer_max_tokens)
    tokens.add("answer", ans_resp.prompt_tokens, ans_resp.completion_tokens)

    if trace is not None:
        trace.answer_context = context
        trace.answer_prompt = ans_resp.prompt or ""
        trace.answer_raw = ans_resp.text
        trace.retrieved_session_ids = retrieved_session_ids

    return _finalize(
        case,
        "graph_memory",
        ans_resp.text,
        retrieved=retrieved_session_ids,
        latency=latency,
        tokens=tokens,
    )


# ---------- helpers ----------

def _chunk_session(session: Session, granularity: str) -> List[str]:
    if granularity == "session":
        body = session.as_text()
        return [body] if body.strip() else []
    if granularity == "turn":
        # one chunk per user turn, paired with the immediately following
        # assistant turn for context
        chunks: List[str] = []
        i = 0
        turns = session.turns
        while i < len(turns):
            if turns[i].role == "user":
                buf = [f"user: {turns[i].content}"]
                if i + 1 < len(turns) and turns[i + 1].role == "assistant":
                    buf.append(f"assistant: {turns[i + 1].content}")
                    i += 2
                else:
                    i += 1
                chunks.append("\n".join(buf))
            else:
                i += 1
        return chunks
    raise ValueError(f"unknown granularity: {granularity}")


def _list_md(d: Path) -> Set[str]:
    if not d.exists():
        return set()
    return {p.name for p in d.iterdir() if p.suffix == ".md"}


def _reset_memory_dir(root: Path) -> None:
    if root.exists():
        shutil.rmtree(root)
    (root / "notes").mkdir(parents=True, exist_ok=True)
    # Empty ontology — the system will run without curated tags. Swap to
    # a real ontology.md by copying it in here before calling the runner.
    (root / "ontology.md").write_text("", encoding="utf-8")


def _finalize(
    case: TestCase,
    system: str,
    predicted: str,
    retrieved: List[str],
    latency: LatencyMeter,
    tokens: TokenMeter,
) -> CaseResult:
    metrics = {
        "recall_at_1": recall_at_k(retrieved, case.answer_session_ids, 1),
        "recall_at_3": recall_at_k(retrieved, case.answer_session_ids, 3),
        "recall_at_5": recall_at_k(retrieved, case.answer_session_ids, 5),
        "precision_at_5": precision_at_k(retrieved, case.answer_session_ids, 5),
        "mrr": mrr(retrieved, case.answer_session_ids),
        "answer_f1": token_f1(predicted, case.gold_answer),
        "answer_em": exact_match(predicted, case.gold_answer),
    }
    return CaseResult(
        question_id=case.question_id,
        question_type=case.question_type,
        question=case.question,
        system=system,
        predicted=predicted,
        gold=case.gold_answer,
        retrieved_session_ids=retrieved,
        metrics=metrics,
        latency=latency.as_dict(),
        tokens=tokens.as_dict(),
    )
