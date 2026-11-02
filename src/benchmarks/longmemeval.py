"""LongMemEval benchmark adapter."""

import json
import re
import unicodedata
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Mapping, Sequence, Tuple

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
from src.ingestion.source_artifacts import build_source_exclusion

_LONGMEMEVAL_DATETIME_FORMAT = "%Y/%m/%d (%a) %H:%M"
LONGMEMEVAL_MESSAGE_NORMALIZATION_VERSION = "role_aware_messages_v2"
SYNTHETIC_NO_RESPONSE_POLICY_VERSION = "longmemeval_synthetic_no_response_v1"
_NO_RESPONSE_USER = re.compile(
    r"\(I did not generate a response here, as the conversation is already concluded\. "
    r"The user has [^.!?()\n]+\.\)"
)
_NO_RESPONSE_ASSISTANT = re.compile(
    r"This conversation has reached its natural conclusion\. "
    r"The user has [^.!?()\n]+\. "
    r"There's no need for further assistance or follow-up questions\. "
    r"The goal of providing helpful and informative responses has been achieved!"
)


def _synthetic_no_response_exclusion(user_text, assistant_text, metadata):
    """Recognize only a complete pair of explicit generation-status records."""
    if (
        metadata["has_answer"]
        or not _NO_RESPONSE_USER.fullmatch(user_text)
        or not _NO_RESPONSE_ASSISTANT.fullmatch(assistant_text)
    ):
        return None
    return build_source_exclusion(
        policy_version=SYNTHETIC_NO_RESPONSE_POLICY_VERSION,
        reason="synthetic_no_response",
        messages=[
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": assistant_text},
        ],
        source_message_indices=metadata["source_message_indices"],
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
    if not s:
        return None
    try:
        return datetime.strptime(s, _LONGMEMEVAL_DATETIME_FORMAT)
    except ValueError:
        pass

    try:
        match = re.search(r"(\d{4})/(\d{2})/(\d{2}).*?(\d{2}):(\d{2})", s)
        if match:
            y, m, d, hh, mm = map(int, match.groups())
            return datetime(y, m, d, hh, mm)
    except Exception:
        pass

    d = _parse_session_date(s)
    return datetime.combine(d, datetime.min.time()) if d else None


def _ordered_interaction_datetime(
    session_datetime: datetime,
    note_ordinal: int,
) -> datetime:
    """Synthesizes deterministic timestamps preserving session time and utterance order.

    Adds microseconds based on note_ordinal to maintain strict monotonic ordering
    without inventing elapsed minutes or colliding with subsequent sessions.
    """
    return session_datetime + timedelta(microseconds=note_ordinal)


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
    for idx, item in enumerate(raw):
        if not isinstance(item, dict):
            raise BenchmarkDataError(f"Record at index {idx} must be a dict, got {type(item).__name__}")
    return raw


@dataclass(frozen=True)
class _NormalizedSession:
    session_id: str
    session_occurrence: int
    occurred_at: datetime
    raw_date: str
    messages: tuple[Tuple[str, str, int, int | None, tuple[int, ...]], ...]
    original_index: int


def _parse_session_messages(
    turns_raw: Sequence[Mapping[str, Any]], *, case_id: str, session_id: str
) -> tuple[Tuple[str, str, int, int | None, tuple[int, ...]], ...]:
    """Pair adjacent nonempty user/assistant messages without changing their roles.

    A message without an adjacent counterpart remains a one-speaker interaction.
    Raw indices are retained so every nonempty source message can be audited.
    """
    messages: list[tuple[int, str, str, bool]] = []
    for raw_index, turn in enumerate(turns_raw):
        if not isinstance(turn, Mapping):
            raise BenchmarkDataError(
                f"Invalid message in case {case_id}, session {session_id}, index {raw_index}"
            )
        role = turn.get("role")
        if role not in ("user", "assistant"):
            raise BenchmarkDataError(
                f"Invalid role {role!r} in case {case_id}, session {session_id}, index {raw_index}"
            )
        content = turn.get("content", "")
        if not isinstance(content, str):
            raise BenchmarkDataError(
                f"Invalid content in case {case_id}, session {session_id}, index {raw_index}"
            )
        text = remove_format_characters(content).strip()
        if text:
            messages.append((raw_index, role, text, bool(turn.get("has_answer", False))))

    paired: list[Tuple[str, str, int, int | None, tuple[int, ...]]] = []
    index = 0
    while index < len(messages):
        raw_index, role, content, has_answer = messages[index]
        if role == "user":
            if index + 1 < len(messages) and messages[index + 1][1] == "assistant":
                assistant_index, _, assistant_text, assistant_has_answer = messages[index + 1]
                answer_indices = tuple(
                    message_index
                    for message_index, marked in (
                        (raw_index, has_answer),
                        (assistant_index, assistant_has_answer),
                    )
                    if marked
                )
                paired.append(
                    (content, assistant_text, raw_index, assistant_index, answer_indices)
                )
                index += 2
                continue
            paired.append(
                (content, "", raw_index, None, (raw_index,) if has_answer else ())
            )
        else:
            paired.append(
                ("", content, raw_index, raw_index, (raw_index,) if has_answer else ())
            )
        index += 1
    return tuple(paired)


class LongMemEvalAdapter(BenchmarkAdapter):
    name = "longmemeval"

    def _parse_records(self, records: list[dict]) -> list[BenchmarkCase]:
        cases = []
        for rec_idx, rec in enumerate(records):
            if not isinstance(rec, dict):
                raise BenchmarkDataError(f"LongMemEval record at index {rec_idx} must be a dict, got {type(rec).__name__}")
            case_id = rec.get("question_id")
            if not isinstance(case_id, str) or not case_id.strip():
                raise BenchmarkDataError(f"Missing or invalid question_id in record index {rec_idx}")
            case_id = case_id.strip()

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
            session_occurrences: dict[str, int] = {}
            for idx, (sid, date_str, turns_raw) in enumerate(zip(sids, dates, sessions_raw)):
                session_occurrence = session_occurrences.get(sid, 0) + 1
                session_occurrences[sid] = session_occurrence
                occurred = _parse_session_datetime(date_str)
                if not occurred:
                    # Preserve the benchmark's strict date parsing contract.
                    raise ValueError(f"Could not parse date '{date_str}' for session {sid}")

                paired_turns = _parse_session_messages(
                    turns_raw, case_id=case_id, session_id=sid
                )

                normalized_sessions.append(_NormalizedSession(
                    session_id=sid,
                    session_occurrence=session_occurrence,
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
                for pair_idx, (
                    user_text,
                    assistant_text,
                    orig_t_idx,
                    assistant_idx,
                    answer_message_indices,
                ) in enumerate(session.messages):
                    day_counters[s_date_str] = day_counters.get(s_date_str, 0) + 1
                    turn_num = day_counters[s_date_str]

                    occurred_at = _ordered_interaction_datetime(
                        session_datetime=session.occurred_at,
                        note_ordinal=turn_num,
                    )

                    # Message-based, versioned IDs prevent legacy positional
                    # notes and audits from being reused under corrected roles.
                    interaction_prefix = session.session_id
                    if session.session_occurrence > 1:
                        interaction_prefix = (
                            f"{interaction_prefix}:occ-{session.session_occurrence:03d}"
                        )
                    inter = BenchmarkInteraction(
                        interaction_id=f"{interaction_prefix}:role-v2:msg-{orig_t_idx + 1:04d}",
                        source_id=session.session_id,
                        session_id=session.session_id,
                        user_text=user_text,
                        assistant_text=assistant_text,
                        occurred_at=occurred_at,
                        note_date=session.occurred_at.date(),
                        note_ordinal=turn_num,
                        metadata={
                            "turn_index": pair_idx + 1,
                            "turn_num": turn_num,
                            "original_turn_index": orig_t_idx,
                            "original_assistant_index": assistant_idx,
                            "source_message_indices": (
                                (orig_t_idx, assistant_idx)
                                if user_text and assistant_idx is not None
                                else (orig_t_idx,)
                            ),
                            "has_answer": bool(answer_message_indices),
                            "answer_message_indices": answer_message_indices,
                            "message_normalization_version": LONGMEMEVAL_MESSAGE_NORMALIZATION_VERSION,
                            "raw_session_date": session.raw_date,
                            "session_date_time_raw": session.raw_date,
                            "original_session_index": session.original_index,
                            "session_occurrence": session.session_occurrence,
                        }
                    )
                    exclusion = _synthetic_no_response_exclusion(
                        user_text, assistant_text, inter.metadata
                    )
                    if exclusion is not None:
                        inter.metadata["source_exclusion"] = exclusion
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

        self._validate_limit(limit)
        if limit == 0:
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

        self._validate_limit(limit)
        if limit == 0:
            return []

        records = _load_records(dataset_path)
        if limit is not None:
            records = records[:limit]

        # Build the same role-aware interactions used by ingestion so query
        # relevance can point to the particular note containing a
        # ``has_answer`` message. Session IDs remain as coarse provenance.
        cases_by_id = {
            case.case_id: case for case in self._parse_records(records)
        }

        queries = []
        for rec_idx, rec in enumerate(records):
            if not isinstance(rec, dict):
                raise BenchmarkDataError(f"LongMemEval record at index {rec_idx} must be a dict, got {type(rec).__name__}")
            case_id = rec.get("question_id")
            if not isinstance(case_id, str) or not case_id.strip():
                raise BenchmarkDataError(f"Missing or invalid question_id in record index {rec_idx}")
            case_id = case_id.strip()

            case = cases_by_id[case_id]
            exact_evidence_ids = tuple(
                interaction.interaction_id
                for interaction in case.interactions
                if interaction.metadata.get("has_answer") is True
            )
            relevance = RelevanceAnnotation(
                source_ids=tuple(rec.get("answer_session_ids") or []),
                evidence_ids=exact_evidence_ids,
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
                    "question_date": rec.get("question_date"),
                    "original_answer_session_ids": list(rec.get("answer_session_ids") or []),
                    "exact_evidence_interaction_ids": exact_evidence_ids,
                    "exact_evidence_basis": "message_has_answer",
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
        interaction_id = note.metadata.get("interaction_id")
        return (
            isinstance(interaction_id, str)
            and interaction_id in query.relevance.evidence_ids
        )

    def gold_relevance_count(
        self,
        query: BenchmarkQuery,
    ) -> int | None:
        return len(set(query.relevance.evidence_ids))

    def result_metadata(
        self,
        query: BenchmarkQuery,
    ) -> Mapping[str, Any]:
        return {
            "question_category": "single-session" if "single-session" in query.question_type else "multi-session",
            "gold_session_ids": query.relevance.source_ids,
            "exact_evidence_interaction_ids": query.relevance.evidence_ids,
            "exact_evidence_basis": query.metadata.get("exact_evidence_basis"),
            "question_date": query.metadata.get("question_date"),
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
