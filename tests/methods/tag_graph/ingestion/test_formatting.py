"""Characterization tests locking TagGraph's own turn/note formatting.

These pin down the exact strings TagGraph builds from neutral messages plus
metadata -- byte-for-byte identical to what the benchmark renderers used to
produce as history_entry/conversation_text before that formatting moved into
this method-owned module. Do not "simplify" these branches without checking
this file: the note-body Markdown is a generated-corpus contract.
"""

from src.ingestion.contracts import IngestionMessage
from src.methods.tag_graph.ingestion.formatting import (
    build_history_entry,
    build_stored_note_text,
)


def _messages(user: str | None, assistant: str | None = None) -> tuple[IngestionMessage, ...]:
    messages = []
    if user:
        messages.append(IngestionMessage(role="user", content=user))
    if assistant:
        messages.append(IngestionMessage(role="assistant", content=assistant))
    return tuple(messages)


# --- Default renderer shape (ATANT / LongMemEval) ---------------------------


def test_default_history_entry_combines_both_roles():
    messages = _messages(
        "Hello, how can I help you?", "I am looking for a bicycle."
    )
    metadata = {"renderer": "default"}
    assert (
        build_history_entry(messages, metadata)
        == "User: Hello, how can I help you?\nAssistant: I am looking for a bicycle."
    )


def test_default_history_entry_keeps_trailing_assistant_label_when_empty():
    messages = _messages("Just user text", "")
    metadata = {"renderer": "default"}
    assert (
        build_history_entry(messages, metadata)
        == "User: Just user text\nAssistant: "
    )


def test_default_history_entry_is_none_when_both_roles_absent():
    metadata = {"renderer": "default"}
    assert build_history_entry((), metadata) == "None"


def test_default_stored_note_text_includes_assistant_section():
    messages = _messages(
        "Hello, how can I help you?", "I am looking for a bicycle."
    )
    metadata = {"renderer": "default"}
    assert build_stored_note_text(messages, metadata) == (
        "### User\nHello, how can I help you?"
        "\n\n---\n\n### Assistant\nI am looking for a bicycle."
    )


def test_default_stored_note_text_omits_empty_assistant_section():
    messages = _messages("Just user text", "")
    metadata = {"renderer": "default"}
    assert build_stored_note_text(messages, metadata) == "### User\nJust user text"


def test_assistant_only_source_keeps_its_role_in_history_and_note():
    messages = _messages(None, "An orphan assistant message")
    metadata = {"renderer": "default"}
    assert build_history_entry(messages, metadata) == "Assistant: An orphan assistant message"
    assert build_stored_note_text(messages, metadata) == "### Assistant\nAn orphan assistant message"


# --- LoCoMo raw_text ---------------------------------------------------------


def test_locomo_raw_text_history_and_note_match_plain_utterance():
    messages = _messages("This is a test utterance.")
    metadata = {
        "renderer": "locomo",
        "rendering_mode": "raw_text",
        "speaker": "Caroline",
        "caption": "A small dog playing with a ball.",
        "text": "This is a test utterance.",
    }
    assert build_history_entry(messages, metadata) == "This is a test utterance."
    assert (
        build_stored_note_text(messages, metadata)
        == "### User\nThis is a test utterance."
    )


# --- LoCoMo speaker_text ------------------------------------------------------


def test_locomo_speaker_text_prefixes_speaker():
    messages = _messages("Caroline: This is a test utterance.")
    metadata = {
        "renderer": "locomo",
        "rendering_mode": "speaker_text",
        "speaker": "Caroline",
        "caption": "A small dog playing with a ball.",
        "text": "This is a test utterance.",
    }
    assert (
        build_history_entry(messages, metadata)
        == "Caroline: This is a test utterance."
    )
    assert (
        build_stored_note_text(messages, metadata)
        == "## Caroline\n\nThis is a test utterance."
    )


# --- LoCoMo speaker_caption ---------------------------------------------------


def test_locomo_speaker_caption_combines_text_and_caption():
    messages = _messages(
        "Caroline: This is a test utterance.\n\n"
        "Associated image caption: A small dog playing with a ball."
    )
    metadata = {
        "renderer": "locomo",
        "rendering_mode": "speaker_caption",
        "speaker": "Caroline",
        "caption": "A small dog playing with a ball.",
        "text": "This is a test utterance.",
    }
    assert build_history_entry(messages, metadata) == (
        "Caroline: This is a test utterance.\n\n"
        "Associated image caption: A small dog playing with a ball."
    )
    assert build_stored_note_text(messages, metadata) == (
        "## Caroline\n\nThis is a test utterance.\n\n"
        "**Associated image caption:** A small dog playing with a ball."
    )


def test_locomo_speaker_caption_only_turn_uses_shared_an_image_phrasing():
    messages = _messages(
        "Caroline shared an image.\n\nAssociated image caption: dog caption"
    )
    metadata = {
        "renderer": "locomo",
        "rendering_mode": "speaker_caption",
        "speaker": "Caroline",
        "caption": "dog caption",
        "text": "",
    }
    assert build_stored_note_text(messages, metadata) == (
        "## Caroline\n\nCaroline shared an image.\n\n"
        "**Associated image caption:** dog caption"
    )


def test_locomo_history_entry_is_empty_not_none_for_empty_turn():
    """Original LoCoMo renderer returned "" (not "None") for an empty turn."""
    metadata = {
        "renderer": "locomo",
        "rendering_mode": "speaker_caption",
        "speaker": "Caroline",
        "caption": "",
        "text": "",
    }
    assert build_history_entry((), metadata) == ""


def test_locomo_missing_speaker_falls_back_to_unknown_speaker():
    messages = _messages("Unknown speaker: Hello")
    metadata = {
        "renderer": "locomo",
        "rendering_mode": "speaker_caption",
        "speaker": "Unknown speaker",
        "caption": "",
        "text": "Hello",
        "missing_speaker": True,
    }
    assert (
        build_stored_note_text(messages, metadata)
        == "## Unknown speaker\n\nHello"
    )
