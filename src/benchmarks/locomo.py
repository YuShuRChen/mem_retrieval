"""LoCoMo benchmark adapter."""

import json
import re
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Optional, Sequence

from src.benchmarks.adapter import BenchmarkAdapter
from src.benchmarks.contracts import (
    BenchmarkCase,
    BenchmarkInteraction,
    BenchmarkQuery,
    RelevanceAnnotation,
    RetrievedNote,
)
from src.benchmarks.errors import BenchmarkDataError


_EVIDENCE_ID_PATTERN = re.compile(r"\bD:?(\d+):(\d+)\b", re.IGNORECASE)


def _coerce_evidence_values(raw_values: object) -> tuple[str, ...]:
    if raw_values is None:
        return ()
    if isinstance(raw_values, str):
        values = (raw_values,)
    elif isinstance(raw_values, Sequence):
        values = tuple(raw_values)
    else:
        values = (raw_values,)
    return tuple(str(value).strip() for value in values if str(value).strip())


def normalize_locomo_evidence_ids(raw_values: object) -> tuple[str, ...]:
    """Normalize recoverable LoCoMo evidence-ID formatting defects.

    A few dataset entries combine several dialogue IDs in one string, add an
    extra colon after ``D``, or zero-pad an utterance number. Unrecognized
    values are retained so genuinely unresolved annotations remain visible.
    """

    normalized: list[str] = []
    seen: set[str] = set()
    for raw_value in _coerce_evidence_values(raw_values):
        matches = list(_EVIDENCE_ID_PATTERN.finditer(raw_value))
        candidates = (
            [
                f"D{int(match.group(1))}:{int(match.group(2))}"
                for match in matches
            ]
            if matches
            else [raw_value]
        )
        for candidate in candidates:
            if candidate not in seen:
                seen.add(candidate)
                normalized.append(candidate)
    return tuple(normalized)


_SESSION_KEY_PATTERN = re.compile(r"^session_(\d+)$")
_LOCOMO_DATETIME_FORMAT = "%I:%M %p on %d %B, %Y"


def parse_locomo_datetime(date_time_str: str) -> datetime:
    """Parse LoCoMo session datetime string (e.g. '4:04 pm on 20 January, 2023') using standard datetime.strptime."""
    if not date_time_str or not isinstance(date_time_str, str):
        raise ValueError(f"Invalid date string: {date_time_str!r}")
    return datetime.strptime(date_time_str.strip(), _LOCOMO_DATETIME_FORMAT)


def parse_locomo_date(date_str: str) -> date:
    """Parse LoCoMo date string into date."""
    return parse_locomo_datetime(date_str).date()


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
    """Private dataset loader for LoCoMo preserving raw order."""
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}")
    try:
        content = dataset_path.read_text(encoding="utf-8")
        data = json.loads(content)
    except json.JSONDecodeError as e:
        raise BenchmarkDataError(f"Malformed JSON in LoCoMo dataset: {e}") from e
        
    if not isinstance(data, list):
        raise BenchmarkDataError(f"LoCoMo dataset root must be a list, got {type(data)}")
        
    return data


class LocomoAdapter(BenchmarkAdapter):
    """Benchmark adapter normalizing LoCoMo dataset records to BenchmarkCase/Query."""
    name = "locomo"

    def load_cases(
        self,
        dataset_path: Path,
        *,
        split: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> Sequence[BenchmarkCase]:
        if split not in (None, "all"):
            raise ValueError(f"Unsupported split: {split}")

        self._validate_limit(limit)
        if limit == 0:
            return []

        records = _load_records(dataset_path)
        if limit is not None:
            records = records[:limit]

        cases = []
        for source_idx, rec in enumerate(records):
            if not isinstance(rec, dict):
                raise BenchmarkDataError(f"LoCoMo record at index {source_idx} must be a dict, got {type(rec).__name__}")
            sample_id = rec.get("sample_id")
            if not isinstance(sample_id, str) or not sample_id.strip():
                raise BenchmarkDataError(f"LoCoMo record at index {source_idx} must have a non-empty string 'sample_id'")
            sample_id = sample_id.strip()

            conv = rec.get("conversation")
            if not isinstance(conv, dict):
                raise BenchmarkDataError(f"LoCoMo record '{sample_id}' must have a dict for 'conversation', got {type(conv).__name__}")

            # Sort keys matching session_<int> to ensure deterministic session order
            session_items = []
            for k in conv.keys():
                m = _SESSION_KEY_PATTERN.match(k)
                if m:
                    session_items.append((int(m.group(1)), k))
            session_items.sort(key=lambda item: item[0])
            session_keys = [k for _, k in session_items]

            # Pre-scan for duplicate dia_id detection within the conversation case
            all_dia_ids = []
            for s_key in session_keys:
                session_turns = conv[s_key]
                if not isinstance(session_turns, list):
                    raise BenchmarkDataError(
                        f"Session '{s_key}' in sample '{sample_id}' must be a list of turns, got {type(session_turns).__name__}"
                    )
                for turn in session_turns:
                    if isinstance(turn, dict) and "dia_id" in turn:
                        all_dia_ids.append(str(turn["dia_id"]))

            from collections import Counter
            dia_counts = Counter(all_dia_ids)

            interactions = []
            date_ordinals = {}
            turn_idx = 1

            for s_idx, s_key in enumerate(session_keys, start=1):
                session_turns = conv[s_key]
                date_time_key = f"{s_key}_date_time"
                date_time_str = conv.get(date_time_key, "")

                try:
                    session_dt = parse_locomo_datetime(date_time_str)
                except Exception as e:
                    raise BenchmarkDataError(
                        f"Malformed or missing date in session '{s_key}' for sample '{sample_id}': {date_time_str!r}"
                    ) from e
                session_date = session_dt.date()

                for u_idx, turn in enumerate(session_turns, start=1):
                    if not isinstance(turn, dict):
                        raise BenchmarkDataError(
                            f"Turn {u_idx} in session '{s_key}' for sample '{sample_id}' must be a dict, got {type(turn).__name__}"
                        )
                    text = (turn.get("text") or "").strip()
                    blip = (turn.get("blip_caption") or "").strip()

                    # Normalization policy: skip if both text and caption are empty/missing
                    if not text and not blip:
                        continue

                    dia_id = turn.get("dia_id")
                    dia_id_str = str(dia_id) if dia_id is not None else f"turn_{turn_idx}"

                    # Reject duplicate native evidence IDs
                    if dia_counts[dia_id_str] > 1:
                        raise BenchmarkDataError(
                            f"Duplicate native evidence ID detected: '{dia_id_str}' in session '{s_key}' for sample '{sample_id}'"
                        )
                    interaction_id = dia_id_str
                    source_id = dia_id_str

                    speaker = turn.get("speaker", "Unknown")
                    note_date = session_date
                    date_str = note_date.isoformat()
                    date_ordinals[date_str] = date_ordinals.get(date_str, 0) + 1
                    note_ordinal = date_ordinals[date_str]

                    occurred_at = _ordered_interaction_datetime(
                        session_datetime=session_dt,
                        note_ordinal=note_ordinal,
                    )

                    meta = {
                        "speaker": speaker,
                        "dia_id": dia_id_str,
                        "session_id": s_key,
                        "unqualified_dia_id": dia_id_str,
                        "session_date_time_raw": date_time_str,
                    }
                    if blip:
                        meta["blip_caption"] = blip
                        meta["media_type"] = "image"
                        meta["media_id"] = dia_id_str
                        meta["multimodal"] = True
                    else:
                        meta["multimodal"] = False

                    interaction = BenchmarkInteraction(
                        interaction_id=interaction_id,
                        source_id=source_id,
                        session_id=s_key,
                        user_text=text,
                        assistant_text="",
                        occurred_at=occurred_at,
                        note_date=note_date,
                        note_ordinal=note_ordinal,
                        metadata=meta
                    )
                    interactions.append(interaction)
                    turn_idx += 1

            case_metadata = {
                "source_index": source_idx,
                "session_count": len(session_keys),
                "speaker_a": conv.get("speaker_a"),
                "speaker_b": conv.get("speaker_b"),
            }

            case = BenchmarkCase(
                benchmark="locomo",
                case_id=sample_id,
                display_name=sample_id,
                interactions=tuple(interactions),
                metadata=case_metadata
            )
            cases.append(case)

        return cases

    def load_queries(
        self,
        dataset_path: Path,
        *,
        split: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> Sequence[BenchmarkQuery]:
        if split not in (None, "all"):
            raise ValueError(f"Unsupported split: {split}")

        self._validate_limit(limit)
        if limit == 0:
            return []

        records = _load_records(dataset_path)
        queries = []

        for source_idx, rec in enumerate(records):
            if not isinstance(rec, dict):
                raise BenchmarkDataError(f"LoCoMo record at index {source_idx} must be a dict, got {type(rec).__name__}")
            sample_id = rec.get("sample_id")
            if not isinstance(sample_id, str) or not sample_id.strip():
                raise BenchmarkDataError(f"LoCoMo record at index {source_idx} must have a non-empty string 'sample_id'")
            sample_id = sample_id.strip()

            qa_list = rec.get("qa")
            if qa_list is None:
                qa_list = []
            elif not isinstance(qa_list, list):
                raise BenchmarkDataError(f"LoCoMo record '{sample_id}' must have a list for 'qa', got {type(qa_list).__name__}")

            conv = rec.get("conversation")
            if conv is not None and not isinstance(conv, dict):
                raise BenchmarkDataError(f"LoCoMo record '{sample_id}' must have a dict for 'conversation', got {type(conv).__name__}")
            conv = conv or {}

            for q_idx, qa in enumerate(qa_list, start=1):
                if not isinstance(qa, dict):
                    raise BenchmarkDataError(f"Question {q_idx} in LoCoMo record '{sample_id}' must be a dict, got {type(qa).__name__}")
                question_text = qa.get("question", "")
                answer = qa.get("answer", "")
                raw_evidence_ids = _coerce_evidence_values(
                    qa.get("evidence", [])
                )
                evidence_ids = normalize_locomo_evidence_ids(
                    raw_evidence_ids
                )
                category = qa.get("category")

                query_id = f"{sample_id}_q{q_idx}"
                relevance = RelevanceAnnotation(
                    evidence_ids=tuple(evidence_ids),
                    source_ids=tuple(evidence_ids)
                )

                question_type = str(category) if category is not None else "unknown"

                # Find session references
                session_references = []
                has_multimodal_evidence = False
                for k, v in conv.items():
                    if k.startswith("session_") and isinstance(v, list):
                        for turn in v:
                            if str(turn.get("dia_id")) in evidence_ids:
                                if k not in session_references:
                                    session_references.append(k)
                                if turn.get("blip_caption"):
                                    has_multimodal_evidence = True

                query_metadata = {
                    "question_category": category,
                    "adversarial_answer": qa.get("adversarial_answer"),
                    "conversation_id": sample_id,
                    "evidence_ids": evidence_ids,
                    "raw_evidence_ids": raw_evidence_ids,
                    "evidence_ids_normalized": (
                        evidence_ids != raw_evidence_ids
                    ),
                    "multimodal": has_multimodal_evidence,
                    "session_references": tuple(session_references),
                    "source_index": source_idx,
                }

                query = BenchmarkQuery(
                    benchmark="locomo",
                    query_id=query_id,
                    case_id=sample_id,
                    question=question_text,
                    gold_answer=answer,
                    question_type=question_type,
                    relevance=relevance,
                    metadata=query_metadata
                )
                queries.append(query)

        if limit is not None:
            queries = queries[:limit]

        return queries

    def output_case_name(
        self,
        case: BenchmarkCase,
    ) -> str:
        sanitized = self._sanitize_case_id(case.case_id)
        source_idx = case.metadata.get("source_index", 0)
        return f"{source_idx:03d}_{sanitized}"

    def is_relevant(
        self,
        query: BenchmarkQuery,
        note: RetrievedNote,
    ) -> bool:
        if note.source_id is None:
            return False

        def unqualify(val: str) -> str:
            if val.startswith("session_") and ":" in val:
                return val.split(":", 1)[1]
            return val

        unqualified_note_id = unqualify(note.source_id)
        unqualified_evidence_ids = {
            unqualify(ev) for ev in query.relevance.evidence_ids
        }
        return unqualified_note_id in unqualified_evidence_ids

    def gold_relevance_count(
        self,
        query: BenchmarkQuery,
    ) -> int:
        def unqualify(val: str) -> str:
            if val.startswith("session_") and ":" in val:
                return val.split(":", 1)[1]
            return val

        unqualified_evidence_ids = {
            unqualify(ev) for ev in query.relevance.evidence_ids
        }
        return len(unqualified_evidence_ids)

    def result_metadata(
        self,
        query: BenchmarkQuery,
    ) -> dict[str, Any]:
        return {
            "question_category": query.metadata.get("question_category"),
            "adversarial_answer": query.metadata.get("adversarial_answer"),
            "conversation_id": query.case_id,
            "session_references": query.metadata.get("session_references", ()),
            "evidence_ids": query.relevance.evidence_ids,
            "multimodal": query.metadata.get("multimodal", False),
            "source_index": query.metadata.get("source_index", 0),
        }
