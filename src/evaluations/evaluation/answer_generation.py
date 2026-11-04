"""Benchmark-aware prompts for downstream answer generation.

Retrieval methods return neutral :class:`RetrievedNote` objects. This module
owns the benchmark-specific presentation layer used by the answer reader so
TagGraph and baseline retrievers can share exactly the same reader protocol.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

from src.benchmarks.contracts import BenchmarkQuery, RetrievedNote


PromptBuilder = Callable[..., str]

_TAG_HEADER = re.compile(
    r"(?:^|\s)#(?:who|what|when|where|why|preference|system)(?:[:/])",
    re.IGNORECASE,
)
_DATE_HEADER = re.compile(r"^#{1,6}\s+\d{4}-\d{2}-\d{2}\s*$")
_FILENAME_DATE = re.compile(r"^(\d{4}-\d{2}-\d{2})-")


@dataclass(frozen=True)
class AnswerGenerationSettings:
    """Generation settings frozen by a benchmark answer protocol."""

    protocol: str
    max_tokens: int
    temperature: float = 0.0


def render_note_body(note: RetrievedNote) -> str:
    """Remove TagGraph's generated tag header while retaining note evidence."""

    content = note.text.strip()
    lines = content.splitlines()
    if lines and (
        _TAG_HEADER.search(lines[0]) or _DATE_HEADER.match(lines[0].strip())
    ):
        return "\n".join(lines[1:]).strip()
    return content


# Retain the private name for older callers while exposing the exact reader
# representation to context packers and token-accounting code.
_note_body = render_note_body


def _note_date(note: RetrievedNote) -> str:
    value = note.metadata.get("note_date")
    if value is not None:
        return value.isoformat() if hasattr(value, "isoformat") else str(value)
    match = _FILENAME_DATE.match(note.filename)
    return match.group(1) if match else "unknown"


def _structured_notes(
    notes: Sequence[RetrievedNote],
    *,
    chronological: bool,
) -> list[dict[str, object]]:
    records = [
        {
            "retrieval_rank": note.rank,
            "recorded_date": _note_date(note),
            "source_session": note.metadata.get("session_id") or note.source_id,
            "content": render_note_body(note),
        }
        for note in notes
    ]
    if chronological:
        records.sort(
            key=lambda item: (
                str(item["recorded_date"]),
                int(item["retrieval_rank"]),
            )
        )
    return records


def build_answer_prompt(
    *,
    notes: Sequence[RetrievedNote],
    question: str | None = None,
    query: BenchmarkQuery | None = None,
) -> str:
    """Legacy generic prompt retained for compatibility and diagnostics."""

    resolved_question = query.question if query is not None else (question or "")
    context_parts = [
        f"### Session Segment ({note.filename})\n{render_note_body(note)}"
        for note in notes
    ]
    context = "\n\n".join(context_parts)
    return f"""You are a helpful AI assistant. Answer the user's query using only the retrieved context below.
If the answer cannot be found in the context, say "I don't know" or that you do not have a record of it.
Do not invent information.

<context>
{context}
</context>

Question: {resolved_question}
Answer:"""


def build_longmemeval_prompt(
    *,
    query: BenchmarkQuery,
    notes: Sequence[RetrievedNote],
    question: str | None = None,
    reading_method: str = "chain-of-note",
) -> str:
    """Adapt LongMemEval's dated JSON reader prompt to retrieved notes."""

    history = json.dumps(
        _structured_notes(notes, chronological=True),
        ensure_ascii=False,
        indent=2,
    )
    question_date = str(query.metadata.get("question_date") or "unknown")
    if reading_method == "direct":
        instruction = (
            "Answer the question based on the relevant memory notes. Give a concise "
            "answer, and do not add unsupported information."
        )
        answer_label = "Answer:"
    elif reading_method == "chain-of-note":
        instruction = (
            "First identify the information in each note that is relevant to the "
            "question. Then combine the relevant information, account for when each "
            "event occurred, and reason to the answer. End with a line beginning "
            "\"Final answer:\". If the question is unanswerable from the notes, say so."
        )
        answer_label = "Relevant information and answer:"
    else:
        raise ValueError(
            f"Unsupported LongMemEval reading method: {reading_method}"
        )

    return f"""I will give you memory notes derived from history chats between you and a user. Each note includes its recorded date.

{instruction}

Memory Notes (JSON):
{history}

Current Date: {question_date}
Question: {query.question}
{answer_label}"""


def _locomo_adversarial_choices(query: BenchmarkQuery) -> tuple[str, str]:
    """Place the gold option deterministically without process-random hashes."""

    digest = hashlib.sha256(query.query_id.encode("utf-8")).digest()[0]
    unavailable = "Not mentioned in the conversation"
    distractor = str(
        query.metadata.get("adversarial_answer") or query.gold_answer
    )
    if digest % 2 == 0:
        return unavailable, distractor
    return distractor, unavailable


def build_locomo_prompt(
    *,
    query: BenchmarkQuery,
    notes: Sequence[RetrievedNote],
    question: str | None = None,
    reading_method: str = "official",
) -> str:
    """Use LoCoMo's short-answer protocol and category-specific instructions."""

    if reading_method != "official":
        raise ValueError(f"Unsupported LoCoMo reading method: {reading_method}")
    context = json.dumps(
        _structured_notes(notes, chronological=False),
        ensure_ascii=False,
        indent=2,
    )
    category = str(query.metadata.get("question_category", query.question_type))
    rendered_question = query.question
    instruction = (
        "Based on the context, write a short answer in a few words. Use exact "
        "words from the context whenever possible."
    )
    if category == "2":
        rendered_question += (
            " Use the recorded dates to answer with an approximate date."
        )
    elif category == "5":
        option_a, option_b = _locomo_adversarial_choices(query)
        rendered_question += (
            f" Select the correct answer: (a) {option_a} (b) {option_b}. "
            "Return the selected answer text, not only its letter."
        )
        instruction = "Based on the context, answer the following question."

    return f"""Below are retrieved records from a conversation between two people. Dates are included with the records.

Context (JSON):
{context}

{instruction}

Question: {rendered_question}
Short answer:"""


def build_atant_prompt(
    *,
    query: BenchmarkQuery,
    notes: Sequence[RetrievedNote],
    question: str | None = None,
    reading_method: str = "official",
) -> str:
    """Produce the concise literal answer expected by ATANT's substring scorer."""

    if reading_method != "official":
        raise ValueError(f"Unsupported ATANT reading method: {reading_method}")
    context = json.dumps(
        _structured_notes(notes, chronological=True),
        ensure_ascii=False,
        indent=2,
    )
    return f"""Answer the verification question using only the retrieved memory records.
Give a concise answer and preserve the exact names, numbers, and phrases used in the records whenever possible.

Memory Records (JSON):
{context}

Question: {query.question}
Short answer:"""


def get_answer_prompt_builder(
    benchmark: str,
    *,
    reading_method: str | None = None,
) -> PromptBuilder:
    """Return the frozen prompt builder for a benchmark."""

    benchmark_norm = benchmark.strip().lower()
    if benchmark_norm == "longmemeval":
        method = reading_method or "chain-of-note"
        if method == "official":
            method = "chain-of-note"
        return lambda **kwargs: build_longmemeval_prompt(
            **kwargs, reading_method=method
        )
    if benchmark_norm == "locomo":
        method = reading_method or "official"
        return lambda **kwargs: build_locomo_prompt(
            **kwargs, reading_method=method
        )
    if benchmark_norm == "atant":
        method = reading_method or "official"
        return lambda **kwargs: build_atant_prompt(
            **kwargs, reading_method=method
        )
    raise ValueError(f"No answer prompt protocol for benchmark: {benchmark}")


def get_answer_generation_settings(
    benchmark: str,
    *,
    reading_method: str | None = None,
) -> AnswerGenerationSettings:
    benchmark_norm = benchmark.strip().lower()
    if benchmark_norm == "longmemeval":
        protocol = reading_method or "chain-of-note"
        if protocol == "official":
            protocol = "chain-of-note"
        return AnswerGenerationSettings(
            protocol=protocol,
            max_tokens=800,
        )
    if benchmark_norm == "locomo":
        return AnswerGenerationSettings(protocol="official", max_tokens=50)
    if benchmark_norm == "atant":
        return AnswerGenerationSettings(protocol="official", max_tokens=64)
    raise ValueError(f"No answer generation settings for benchmark: {benchmark}")


class PromptedAnswerGenerator:
    """Invoke one reader with a benchmark-owned prompt and fixed decoding."""

    def __init__(
        self,
        *,
        llm: Any,
        prompt_builder: PromptBuilder = build_answer_prompt,
        max_tokens: int = 256,
        temperature: float = 0.0,
        cache: Optional[Any] = None,
        log_fn: Callable[[str], None] = print,
    ):
        self.llm = llm
        self.prompt_builder = prompt_builder
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.cache = cache
        self.log_fn = log_fn

    def generate(
        self,
        *,
        query: BenchmarkQuery,
        retrieved_notes: Sequence[RetrievedNote],
    ) -> str:
        prompt = self.prompt_builder(
            query=query,
            question=query.question,
            notes=retrieved_notes,
        )
        response = self.llm.generate(
            prompt,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
        )
        return response.text.strip()
