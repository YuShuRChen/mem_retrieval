import json
import re
import unicodedata
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Mapping, Sequence, Tuple

from src.evaluations.benchmarking.contracts import (
    BenchmarkCase,
    BenchmarkInteraction,
    BenchmarkQuery,
    RelevanceAnnotation,
    RetrievedNote,
)
from src.evaluations.benchmarking.errors import (
    BenchmarkDataError,
    UnsupportedBenchmarkOperation,
)


def remove_format_characters(text: str) -> str:
    """Remove format characters (Unicode Cf category) from text."""
    if not text:
        return ""
    return "".join(
        ch for ch in text
        if unicodedata.category(ch) != "Cf"
    )


def _parse_session_date(date_str: str) -> date | None:
    """Parse session date string into a date, or None if unparseable."""
    s = (date_str or "").strip()
    if "/" in s:
        parts = s.split(" ")[0].split("/")
        if len(parts) == 3:
            try:
                return date(int(parts[0]), int(parts[1]), int(parts[2]))
            except ValueError:
                pass
    try:
        return date.fromisoformat(s[:10])
    except ValueError:
        return None


def _parse_session_datetime(date_str: str) -> datetime | None:
    """Parse the full date and time for accurate chronological sorting."""
    s = (date_str or "").strip()
    try:
        match = re.search(r"(\d{4})/(\d{2})/(\d{2}).*?(\d{2}):(\d{2})", s)
        if match:
            y, m, d, hh, mm = map(int, match.groups())
            return datetime(y, m, d, hh, mm)
    except Exception:
        pass

    d = _parse_session_date(s)
    return datetime.combine(d, datetime.min.time()) if d else None


def _load_records(dataset_path: Path) -> list[dict]:
    """Internal function for loading and validating raw records."""
    if not dataset_path.exists():
        raise FileNotFoundError(f"File not found: {dataset_path}")
    try:
        content = dataset_path.read_text(encoding="utf-8")
        raw = json.loads(content)
    except Exception as e:
        raise BenchmarkDataError(f"Failed to parse JSON: {e}") from e
        
    if not isinstance(raw, list):
        raise BenchmarkDataError("Expected a JSON array of cases")
    return raw


@dataclass(frozen=True)
class _NormalizedSession:
    session_id: str
    occurred_at: datetime
    raw_date: str
    messages: tuple[Tuple[str, str, int], ...]
    original_index: int


class LongMemEvalAdapter:
    name = "longmemeval"

    def _parse_records(self, records: list[dict]) -> list[BenchmarkCase]:
        cases = []
        for rec_idx, rec in enumerate(records):
            case_id = rec.get("question_id", "")
            if not case_id:
                raise BenchmarkDataError(f"Missing question_id in record index {rec_idx}")

            sids = rec.get("haystack_session_ids") or []
            dates = rec.get("haystack_dates") or [""] * len(sids)
            sessions_raw = rec.get("haystack_sessions") or []

            # 6. Preserve list alignment padding logic
            if not (len(sids) == len(dates) == len(sessions_raw)):
                n = max(len(sids), len(dates), len(sessions_raw))
                sids = (sids + [f"_pad_{i}" for i in range(n)])[:n]
                dates = (dates + [""] * n)[:n]
                sessions_raw = (sessions_raw + [[]] * n)[:n]

            # Parse and normalize raw sessions
            normalized_sessions = []
            for idx, (sid, date_str, turns_raw) in enumerate(zip(sids, dates, sessions_raw)):
                occurred = _parse_session_datetime(date_str)
                if not occurred:
                    # Same date parsing error raise as longmemeval_to_taggraph
                    raise ValueError(f"Could not parse date '{date_str}' for session {sid}")

                # Pair session turns
                paired_turns = []
                for t_idx in range(0, len(turns_raw), 2):
                    user_turn = turns_raw[t_idx]
                    assistant_turn = turns_raw[t_idx + 1] if t_idx + 1 < len(turns_raw) else None
                    
                    user_text = remove_format_characters(user_turn.get("content", "")).strip()
                    assistant_text = (
                        remove_format_characters(assistant_turn.get("content", "")).strip()
                        if assistant_turn else ""
                    )
                    paired_turns.append((user_text, assistant_text, t_idx))

                normalized_sessions.append(_NormalizedSession(
                    session_id=sid,
                    occurred_at=occurred,
                    raw_date=date_str,
                    messages=tuple(paired_turns),
                    original_index=idx
                ))

            # 7. Sort sessions by full datetime and original index tie breaker (Timsort stability)
            sorted_sessions = sorted(
                normalized_sessions,
                key=lambda s: (s.occurred_at, s.original_index)
            )

            # 11. Map sessions to canonical interactions
            interactions = []
            day_counters = {}
            for session in sorted_sessions:
                s_date_str = session.occurred_at.date().isoformat()
                for pair_idx, (user_text, assistant_text, orig_t_idx) in enumerate(session.messages):
                    day_counters[s_date_str] = day_counters.get(s_date_str, 0) + 1
                    turn_num = day_counters[s_date_str]

                    if not user_text:
                        # 9. Skip empty user turn
                        continue

                    inter = BenchmarkInteraction(
                        interaction_id=f"{session.session_id}:turn-{pair_idx + 1:03d}",
                        source_id=session.session_id,
                        session_id=session.session_id,
                        user_text=user_text,
                        assistant_text=assistant_text,
                        occurred_at=session.occurred_at,
                        note_date=session.occurred_at.date(),
                        note_ordinal=turn_num,
                        metadata={
                            "turn_index": pair_idx + 1,
                            "turn_num": turn_num,
                            "original_turn_index": orig_t_idx,
                            "raw_session_date": session.raw_date,
                            "original_session_index": session.original_index,
                        }
                    )
                    interactions.append(inter)

            cases.append(BenchmarkCase(
                benchmark="longmemeval",
                case_id=case_id,
                display_name=case_id,
                interactions=tuple(interactions),
                metadata={
                    "source_index": rec_idx,
                    "question_type": rec.get("question_type", "unknown"),
                }
            ))

        return cases

    def load_cases(
        self,
        dataset_path: Path,
        *,
        split: str | None = None,
        limit: int | None = None,
    ) -> Sequence[BenchmarkCase]:
        if split not in (None, "all"):
            raise UnsupportedBenchmarkOperation(
                "LongMemEval datasets are supplied as preselected split files"
            )

        if limit is not None:
            if limit < 0:
                raise ValueError("Limit must be non-negative")
            elif limit == 0:
                return []

        records = _load_records(dataset_path)
        if limit is not None:
            records = records[:limit]

        return self._parse_records(records)

    def load_queries(
        self,
        dataset_path: Path,
        *,
        split: str | None = None,
        limit: int | None = None,
    ) -> Sequence[BenchmarkQuery]:
        if split not in (None, "all"):
            raise UnsupportedBenchmarkOperation(
                "LongMemEval datasets are supplied as preselected split files"
            )

        if limit is not None:
            if limit < 0:
                raise ValueError("Limit must be non-negative")
            elif limit == 0:
                return []

        records = _load_records(dataset_path)
        if limit is not None:
            records = records[:limit]

        queries = []
        for rec in records:
            case_id = rec.get("question_id", "")
            if not case_id:
                raise BenchmarkDataError("Missing question_id in record")

            relevance = RelevanceAnnotation(
                source_ids=tuple(rec.get("answer_session_ids") or [])
            )

            queries.append(BenchmarkQuery(
                benchmark="longmemeval",
                query_id=case_id,
                case_id=case_id,
                question=rec.get("question", ""),
                gold_answer=rec.get("answer", ""),
                question_type=rec.get("question_type", "unknown"),
                relevance=relevance,
                metadata={
                    "original_answer_session_ids": list(rec.get("answer_session_ids") or [])
                }
            ))

        return queries

    def output_case_name(
        self,
        case: BenchmarkCase,
    ) -> str:
        return case.case_id

    def is_relevant(
        self,
        query: BenchmarkQuery,
        note: RetrievedNote,
    ) -> bool:
        return (
            note.source_id is not None
            and note.source_id in query.relevance.source_ids
        )

    def gold_relevance_count(
        self,
        query: BenchmarkQuery,
    ) -> int | None:
        return len(set(query.relevance.source_ids))

    def result_metadata(
        self,
        query: BenchmarkQuery,
    ) -> Mapping[str, Any]:
        return {
            "question_category": "single-session" if "single-session" in query.question_type else "multi-session"
        }


def map_notes_to_sessions_canonical(case: BenchmarkCase, case_dir: Path) -> dict[str, str]:
    """Deterministic prefix-matching to map note filenames to original session_ids using BenchmarkCase."""
    note_to_session = {}
    prefix_map = {}
    for inter in case.interactions:
        turn_num = inter.metadata.get("turn_num")
        if turn_num is not None:
            prefix = f"{inter.note_date.isoformat()}-{turn_num:03d}-"
            prefix_map[prefix] = inter.source_id
            
    for prefix, session_id in prefix_map.items():
        for file_path in case_dir.glob(f"{prefix}*.md"):
            if file_path.name != "ontology.md":
                note_to_session[file_path.name] = session_id
                
    return note_to_session


def canonical_case_from_legacy_test_case(test_case, *, source_index: int) -> BenchmarkCase:
    """Helper to convert legacy TestCase object to canonical BenchmarkCase."""
    raw_item = {
        "question_id": test_case.question_id,
        "question_type": test_case.question_type,
        "question": test_case.question,
        "answer": test_case.gold_answer,
        "haystack_session_ids": [s.session_id for s in test_case.sessions],
        "haystack_dates": [s.date for s in test_case.sessions],
        "haystack_sessions": [
            [{"role": t.role, "content": t.content} for t in s.turns]
            for s in test_case.sessions
        ],
        "answer_session_ids": test_case.answer_session_ids
    }
    adapter = LongMemEvalAdapter()
    cases = adapter._parse_records([raw_item])
    # Override source index in metadata if provided
    case = cases[0]
    case.metadata["source_index"] = source_index
    return case
