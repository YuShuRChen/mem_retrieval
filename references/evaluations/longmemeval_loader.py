"""Load LongMemEval test files into a uniform TestCase shape.

LongMemEval ships three sizes (S/M/L) but they share the same JSON
schema. Each item:

  {
    "question_id": str,
    "question_type": str,            # single-session-user, multi-session, ...
    "question": str,
    "answer": str,
    "haystack_session_ids": [str, ...],
    "haystack_dates":       [str, ...],   # ISO yyyy-mm-dd, aligned by index
    "haystack_sessions":    [[turn, ...], ...],   # aligned by index
    "answer_session_ids":   [str, ...]    # subset of haystack_session_ids
  }

A `turn` is `{"role": "user"|"assistant", "content": str}`.

Ported verbatim from the openclaw_mem eval harness — it is self-contained
and the tag_graph benchmark loads the exact same dataset for apples-to-apples
comparison with the openclaw baseline.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Iterator, List, Optional
import re


@dataclass
class Turn:
    role: str
    content: str


@dataclass
class Session:
    session_id: str
    date: str  # ISO yyyy-mm-dd
    turns: List[Turn] = field(default_factory=list)

    def as_text(self) -> str:
        return "\n\n---\n\n".join(f"### {t.role.capitalize()}\n{t.content.strip()}" for t in self.turns)

    def as_date(self) -> Optional[date]:
        """Parse the session date string into a date, or None if unparseable."""
        s = (self.date or "").strip()
        if "/" in s:
            # Handle YYYY/MM/DD
            parts = s.split(" ")[0].split("/")
            if len(parts) == 3:
                try:
                    return date(int(parts[0]), int(parts[1]), int(parts[2]))
                except ValueError:
                    pass
        
        # Fallback to ISO YYYY-MM-DD
        try:
            return date.fromisoformat(s[:10])
        except ValueError:
            return None

    def as_datetime(self) -> Optional[datetime]:
        """Parse the full date and time for accurate chronological sorting."""
        s = (self.date or "").strip()
        # Format usually: 2023/05/20 (Sat) 10:58
        try:
            match = re.search(r"(\d{4})/(\d{2})/(\d{2}).*?(\d{2}):(\d{2})", s)
            if match:
                y, m, d, hh, mm = map(int, match.groups())
                return datetime(y, m, d, hh, mm)
        except Exception:
            pass

        # Fallback to just the date at midnight
        d = self.as_date()
        return datetime.combine(d, datetime.min.time()) if d else None


@dataclass
class TestCase:
    question_id: str
    question_type: str
    question: str
    gold_answer: str
    sessions: List[Session]
    answer_session_ids: List[str]

    def total_turns(self) -> int:
        return sum(len(s.turns) for s in self.sessions)


def load_dataset(path: str | Path) -> List[TestCase]:
    p = Path(path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"{p}: expected a JSON array of cases")
    return [_parse_case(item) for item in raw]


def iter_cases(path: str | Path, limit: Optional[int] = None) -> Iterator[TestCase]:
    cases = load_dataset(path)
    if limit is not None:
        cases = cases[:limit]
    yield from cases


def _parse_case(item: dict) -> TestCase:
    sids = item.get("haystack_session_ids") or []
    dates = item.get("haystack_dates") or [""] * len(sids)
    sessions_raw = item.get("haystack_sessions") or []

    if not (len(sids) == len(dates) == len(sessions_raw)):
        # Be permissive: pad shorter lists, log nothing — caller can decide.
        n = max(len(sids), len(dates), len(sessions_raw))
        sids = (sids + [f"_pad_{i}" for i in range(n)])[:n]
        dates = (dates + [""] * n)[:n]
        sessions_raw = (sessions_raw + [[]] * n)[:n]

    sessions: List[Session] = []
    for sid, date_str, turns_raw in zip(sids, dates, sessions_raw):
        turns = [Turn(role=t.get("role", "user"), content=t.get("content", "")) for t in turns_raw]
        sessions.append(Session(session_id=sid, date=date_str or "", turns=turns))

    return TestCase(
        question_id=item.get("question_id", ""),
        question_type=item.get("question_type", "unknown"),
        question=item.get("question", ""),
        gold_answer=str(item.get("answer", "")),
        sessions=sessions,
        answer_session_ids=list(item.get("answer_session_ids") or []),
    )
