"""ATANT benchmark adapter."""

import json
import re
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Tuple

from src.benchmarks.adapter import BenchmarkAdapter
from src.benchmarks.contracts import (
    BenchmarkCase,
    BenchmarkInteraction,
    BenchmarkQuery,
    RelevanceAnnotation,
    RetrievedNote,
)
from src.benchmarks.errors import (
    BenchmarkDataError,
    UnsupportedBenchmarkOperation,
)

_BASE = date(2026, 1, 5)  # a Monday — week/weekday offsets are added to this
_WEEKDAY = {
    "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
    "friday": 4, "saturday": 5, "sunday": 6,
}


def parse_atant_offset(time_str: str) -> Optional[int]:
    """Best-effort relative-time -> day offset from the Monday anchor."""
    t = (time_str or "").lower()

    # Week component: explicit "week N", or ordinal-week / "next" phrasing.
    week = 0
    m = re.search(r"week\s*(\d+)", t)
    if m:
        week = (int(m.group(1)) - 1) * 7
    elif "fifth" in t:
        week = 28
    elif "fourth" in t:
        week = 21
    elif "third" in t:
        week = 14
    elif "second" in t or "next" in t:
        week = 7

    # "Day N" (only when not already a week-qualified string).
    m = re.search(r"\bday\s*(\d+)", t)
    if m and "week" not in t:
        return int(m.group(1)) - 1

    # Weekday name within the (possibly offset) week.
    for name, idx in _WEEKDAY.items():
        if name in t:
            return week + idx

    return week if week else None


def slug(name: str, maxlen: int = 40) -> str:
    """Filesystem-safe slug for a story title."""
    s = re.sub(r"[^a-z0-9]+", "_", (name or "").lower()).strip("_")
    return (s[:maxlen] or "story").rstrip("_")


def _load_records(dataset_path: Path) -> list[Tuple[int, dict]]:
    """Internal JSONL parser checking line structures and numbering."""
    if not dataset_path.exists():
        raise FileNotFoundError(f"File not found: {dataset_path}")
    
    records = []
    try:
        content = dataset_path.read_text(encoding="utf-8")
        for line_num, line in enumerate(content.splitlines(), start=1):
            line_str = line.strip()
            if not line_str:
                continue
            obj = json.loads(line_str)
            if not isinstance(obj, dict):
                raise BenchmarkDataError(f"Line {line_num}: expected a JSON object, got {type(obj).__name__}")
            records.append((line_num, obj))
    except json.JSONDecodeError as e:
        raise BenchmarkDataError(f"Line {line_num}: invalid JSON: {e}") from e
    return records


def _ordered_interaction_datetime(
    base_datetime: datetime,
    note_ordinal: int,
) -> datetime:
    """Synthesizes deterministic timestamps preserving base day time and batch order.

    Adds microseconds based on note_ordinal to maintain strict monotonic ordering.
    """
    return base_datetime + timedelta(microseconds=note_ordinal)


class AtantAdapter(BenchmarkAdapter):
    """Benchmark adapter normalizing ATANT dataset records to BenchmarkCase/Query."""
    name = "atant"

    def load_cases(
        self,
        dataset_path: Path,
        *,
        split: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> Sequence[BenchmarkCase]:
        if split not in (None, "all", "core") and not (isinstance(split, str) and split.startswith("stress")):
            raise ValueError(f"Unsupported split: {split}")

        self._validate_limit(limit)
        if limit == 0:
            return []

        records = _load_records(dataset_path)
        if split and split != "all":
            records = [(ln, r) for ln, r in records if r.get("split") == split]

        if limit is not None:
            records = records[:limit]

        cases = []
        for line_num, rec in records:
            story_id = rec.get("story_id")
            if story_id is None or (isinstance(story_id, str) and not story_id.strip()):
                raise BenchmarkDataError(f"Line {line_num}: missing or empty 'story_id'")
            story_id_str = str(story_id).strip()
            story_name = rec.get("story_name", "")
            batches = rec.get("batches")
            if batches is None:
                batches = []
            elif not isinstance(batches, list):
                raise BenchmarkDataError(f"Line {line_num}: 'batches' must be a list, got {type(batches).__name__}")

            interactions = []
            day_counters = {}
            last_off = 0

            for b_idx, b in enumerate(batches):
                if not isinstance(b, dict):
                    raise BenchmarkDataError(f"Line {line_num}: batch at index {b_idx} must be a dict, got {type(b).__name__}")
                user_text = (b.get("user_input") or "").strip()
                # Empty user turns are skipped
                if not user_text:
                    continue

                batch_time = b.get("time", "Unknown Time")
                batch_num = b.get("batch", b_idx + 1)

                off = parse_atant_offset(batch_time)
                if off is None:
                    off = last_off
                off = max(off, last_off)
                last_off = off

                occurred_date = _BASE + timedelta(days=off)
                date_str = occurred_date.isoformat()

                day_counters[date_str] = day_counters.get(date_str, 0) + 1
                turn_num = day_counters[date_str]

                synthetic_dt = _ordered_interaction_datetime(
                    base_datetime=datetime.combine(occurred_date, datetime.min.time()),
                    note_ordinal=turn_num,
                )

                inter = BenchmarkInteraction(
                    interaction_id=f"{story_id_str}:batch-{batch_num:03d}",
                    source_id=f"{story_id_str}:batch-{batch_num:03d}",
                    session_id=story_id_str,
                    user_text=user_text,
                    assistant_text="",
                    occurred_at=synthetic_dt,
                    note_date=occurred_date,
                    note_ordinal=turn_num,
                    metadata={
                        "batch_index": b_idx,
                        "raw_time": batch_time,
                        "session_date_time_raw": batch_time,
                        "source_line": line_num,
                    }
                )
                interactions.append(inter)

            cases.append(BenchmarkCase(
                benchmark="atant",
                case_id=story_id_str,
                display_name=story_id_str,
                interactions=tuple(interactions),
                metadata={
                    "story_name": story_name,
                    "split": rec.get("split", "unknown"),
                    "stress_category": rec.get("category", "unknown"),
                    "source_line": line_num,
                    "legacy_output_names": (f"story_{story_id_str}",),
                }
            ))

        return cases

    def load_queries(
        self,
        dataset_path: Path,
        *,
        split: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> Sequence[BenchmarkQuery]:
        if split not in (None, "all", "core") and not (isinstance(split, str) and split.startswith("stress")):
            raise ValueError(f"Unsupported split: {split}")

        self._validate_limit(limit)
        if limit == 0:
            return []

        records = _load_records(dataset_path)
        if split and split != "all":
            records = [(ln, r) for ln, r in records if r.get("split") == split]

        if limit is not None:
            records = records[:limit]

        queries = []
        for line_num, rec in records:
            story_id = rec.get("story_id")
            if story_id is None or (isinstance(story_id, str) and not story_id.strip()):
                raise BenchmarkDataError(f"Line {line_num}: missing or empty 'story_id'")
            story_id_str = str(story_id).strip()
            questions = rec.get("questions")
            if questions is None:
                questions = []
            elif not isinstance(questions, list):
                raise BenchmarkDataError(f"Line {line_num}: 'questions' must be a list, got {type(questions).__name__}")

            for q_idx, q in enumerate(questions, start=1):
                if not isinstance(q, dict):
                    raise BenchmarkDataError(f"Line {line_num}: question at index {q_idx} must be a dict, got {type(q).__name__}")
                q_id = q.get("question_id")
                if not q_id:
                    q_id = f"{story_id_str}:question-{q_idx:03d}"

                raw_contains = q.get("expected_contains")
                if raw_contains is None:
                    expected_contains = ()
                elif isinstance(raw_contains, (list, tuple)):
                    expected_contains = tuple(str(x) for x in raw_contains if str(x).strip())
                else:
                    raise BenchmarkDataError(
                        f"Line {line_num}: 'expected_contains' in question {q_idx} must be a list, got {type(raw_contains).__name__}"
                    )

                relevance = RelevanceAnnotation(
                    expected_substrings=expected_contains
                )

                gold_answer = expected_contains[0] if expected_contains else "N/A"

                query = BenchmarkQuery(
                    benchmark="atant",
                    query_id=str(q_id),
                    case_id=story_id_str,
                    question=q.get("question", ""),
                    gold_answer=gold_answer,
                    question_type=rec.get("category", "unknown"),
                    relevance=relevance,
                    metadata={
                        "split": rec.get("split", "unknown"),
                        "stress_category": rec.get("category", "unknown"),
                        "story_name": rec.get("story_name", ""),
                        "source_line": line_num,
                    }
                )
                queries.append(query)

        return queries

    def output_case_name(self, case: BenchmarkCase) -> str:
        try:
            story_id = int(case.case_id)
            prefix = f"{story_id:03d}"
        except (ValueError, TypeError):
            prefix = self._sanitize_case_id(case.case_id)
        story_name = case.metadata.get("story_name", "")
        return f"{prefix}_{slug(story_name)}"

    def is_relevant(self, query: BenchmarkQuery, note: RetrievedNote) -> bool:
        if not note.text:
            return False
        expected = query.relevance.expected_substrings
        if not expected:
            return False
        note_text_lower = note.text.lower()
        return all(sub.lower() in note_text_lower for sub in expected)

    def gold_relevance_count(self, query: BenchmarkQuery) -> Optional[int]:
        return None

    def result_metadata(self, query: BenchmarkQuery) -> Mapping[str, Any]:
        return {
            "split": query.metadata.get("split", "unknown"),
            "story_name": query.metadata.get("story_name", ""),
            "stress_category": query.metadata.get("stress_category", "unknown"),
            "expected_substrings": query.relevance.expected_substrings,
        }
