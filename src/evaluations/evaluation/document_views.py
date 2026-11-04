"""Build neutral retrieval documents from canonical benchmark history."""

from __future__ import annotations

from collections import OrderedDict
from typing import Iterable, Literal

from src.benchmarks.contracts import BenchmarkCase, BenchmarkInteraction
from src.methods.retrieval.contracts import RetrievalDocument


DocumentView = Literal["raw_turn", "raw_session"]
RAW_DOCUMENT_VIEWS: tuple[DocumentView, ...] = ("raw_turn", "raw_session")


def _unique(values: Iterable[str | None]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(value for value in values if value))


def _render_interaction(interaction: BenchmarkInteraction) -> str:
    """Render only recorded role text; do not add generated tags or summaries."""

    parts = []
    if interaction.user_text:
        parts.append(f"User: {interaction.user_text}")
    if interaction.assistant_text:
        parts.append(f"Assistant: {interaction.assistant_text}")
    return "\n".join(parts)


def build_raw_turn_documents(case: BenchmarkCase) -> tuple[RetrievalDocument, ...]:
    """Return one document per canonical original interaction."""

    documents = []
    seen_ids: set[str] = set()
    for ordinal, interaction in enumerate(case.interactions, start=1):
        document_id = interaction.interaction_id or f"turn:{ordinal:06d}"
        if document_id in seen_ids:
            raise ValueError(
                f"Duplicate interaction/document ID in case {case.case_id}: "
                f"{document_id}"
            )
        seen_ids.add(document_id)
        documents.append(
            RetrievalDocument(
                document_id=document_id,
                text=_render_interaction(interaction),
                source_ids=_unique((interaction.source_id,)),
                interaction_ids=_unique((interaction.interaction_id,)),
                session_id=interaction.session_id,
                occurred_at=interaction.occurred_at,
                metadata={
                    "document_view": "raw_turn",
                    "turn_ordinal": ordinal,
                    "benchmark": case.benchmark,
                    "case_id": case.case_id,
                },
            )
        )
    return tuple(documents)


def build_raw_session_documents(case: BenchmarkCase) -> tuple[RetrievalDocument, ...]:
    """Group original interactions by their recorded session identity."""

    grouped: OrderedDict[str, list[BenchmarkInteraction]] = OrderedDict()
    for ordinal, interaction in enumerate(case.interactions, start=1):
        session_id = interaction.session_id or interaction.source_id
        if not session_id:
            session_id = f"unassigned:{ordinal:06d}"
        grouped.setdefault(session_id, []).append(interaction)

    documents = []
    for session_id, interactions in grouped.items():
        rendered_turns = []
        for ordinal, interaction in enumerate(interactions, start=1):
            rendered = _render_interaction(interaction)
            if rendered:
                rendered_turns.append(f"[Turn {ordinal}]\n{rendered}")
        documents.append(
            RetrievalDocument(
                document_id=f"session:{session_id}",
                text="\n\n".join(rendered_turns),
                source_ids=_unique(
                    interaction.source_id for interaction in interactions
                ),
                interaction_ids=_unique(
                    interaction.interaction_id for interaction in interactions
                ),
                session_id=session_id,
                occurred_at=max(
                    (interaction.occurred_at for interaction in interactions),
                    default=None,
                ),
                metadata={
                    "document_view": "raw_session",
                    "turn_count": len(interactions),
                    "benchmark": case.benchmark,
                    "case_id": case.case_id,
                },
            )
        )
    return tuple(documents)


def build_document_view(
    case: BenchmarkCase,
    *,
    view: str,
) -> tuple[RetrievalDocument, ...]:
    normalized = view.strip().lower().replace("-", "_")
    if normalized == "raw_turn":
        return build_raw_turn_documents(case)
    if normalized == "raw_session":
        return build_raw_session_documents(case)
    raise ValueError(
        f"Unknown document view: {view}. Supported: {RAW_DOCUMENT_VIEWS}"
    )
