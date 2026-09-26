"""Formatting helpers for TagGraph prompts and stored notes.

TagGraph owns turn-history and stored-note formatting: the benchmark layer
hands over role-structured messages plus source-normalization metadata, and
this module is where that becomes prior-turn history context and Markdown
note bodies. The LoCoMo branch mirrors the per-rendering-mode text the
benchmark renderer used to build directly; keep those strings byte-identical
(see tests/methods/tag_graph/ingestion/test_formatting.py) since they are
part of the generated-corpus contract.
"""

import json
from typing import Mapping, Sequence

_LOCOMO_RENDERING_MODES = frozenset({"raw_text", "speaker_text", "speaker_caption"})


def _role_text(messages: Sequence, role: str) -> str:
    return next((m.content for m in messages if m.role == role), "")


def build_history_context(
    previous_user_text: str,
    previous_assistant_text: str,
) -> str:
    """Construct previous turn conversation history context."""
    if not previous_user_text and previous_assistant_text:
        return f"Assistant: {previous_assistant_text}"
    if previous_user_text or previous_assistant_text:
        return f"User: {previous_user_text}\nAssistant: {previous_assistant_text}"
    return "None"


def build_conversation_text(
    user_text: str,
    assistant_text: str,
) -> str:
    """Format turn text to markdown for TagGraph saving."""
    if not user_text:
        return f"### Assistant\n{assistant_text}" if assistant_text else ""
    out = f"### User\n{user_text}"
    if assistant_text:
        out += f"\n\n---\n\n### Assistant\n{assistant_text}"
    return out


def _build_locomo_history_entry(messages: Sequence, metadata: Mapping[str, object]) -> str:
    # Matches the original LoCoMo renderer exactly: an empty turn produced an
    # empty history_entry, not "None". In practice this is unreachable --
    # the case runner skips turns with no user text before ever recording
    # history for them -- but keep it exact rather than assume that stays true.
    return _role_text(messages, "user")


def _build_locomo_stored_note_text(metadata: Mapping[str, object]) -> str:
    mode = metadata.get("rendering_mode", "speaker_caption")
    speaker = metadata.get("speaker") or "Unknown speaker"
    caption = metadata.get("caption") or ""
    text = metadata.get("text") or ""

    if mode == "raw_text":
        if not text and caption:
            return "### User\n[Image shared without textual description]"
        return f"### User\n{text}"

    if mode == "speaker_text":
        if text:
            return f"## {speaker}\n\n{text}"
        if caption:
            return f"## {speaker}\n\n{speaker} shared an image."
        return ""

    # speaker_caption
    if text and caption:
        return f"## {speaker}\n\n{text}\n\n**Associated image caption:** {caption}"
    if caption:
        return (
            f"## {speaker}\n\n{speaker} shared an image.\n\n"
            f"**Associated image caption:** {caption}"
        )
    if text:
        return f"## {speaker}\n\n{text}"
    return ""


def build_history_entry(
    messages: Sequence,
    metadata: Mapping[str, object],
) -> str:
    """Build the prior-turn history context TagGraph carries into the next turn."""
    if metadata.get("rendering_mode") in _LOCOMO_RENDERING_MODES:
        return _build_locomo_history_entry(messages, metadata)
    return build_history_context(
        _role_text(messages, "user"),
        _role_text(messages, "assistant"),
    )


def build_stored_note_text(
    messages: Sequence,
    metadata: Mapping[str, object],
) -> str:
    """Build the Markdown body TagGraph writes for a note."""
    if metadata.get("rendering_mode") in _LOCOMO_RENDERING_MODES:
        return _build_locomo_stored_note_text(metadata)
    return build_conversation_text(
        _role_text(messages, "user"),
        _role_text(messages, "assistant"),
    )


def prepare_taggraph_response(
    tags: dict[str, list[str]],
) -> str:
    """Prepare raw categorized JSON tags to write to TagGraph."""
    flat_tags = {
        category: tags.get(category, [])
        for category in ("who", "what", "when", "where", "why", "extra")
    }
    flat_tags["summary"] = ""
    return json.dumps(flat_tags, indent=2)
