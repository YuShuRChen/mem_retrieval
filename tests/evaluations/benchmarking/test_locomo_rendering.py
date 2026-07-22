from datetime import date, datetime
import pytest

from src.evaluations.benchmarking.contracts import BenchmarkInteraction
from src.evaluations.benchmarking.locomo_rendering import LocomoInteractionRenderer


def test_locomo_rendering_modes():
    dt = datetime(2026, 7, 22, 12, 0)
    inter = BenchmarkInteraction(
        interaction_id="turn_1",
        source_id="s1",
        session_id="session_1",
        note_date=date(2026, 7, 22),
        note_ordinal=1,
        user_text="This is a test utterance.",
        assistant_text="",
        occurred_at=dt,
        metadata={
            "speaker": "Caroline",
            "blip_caption": "A small dog playing with a ball.",
            "media_id": "m1"
        }
    )

    # 1. raw_text mode
    renderer_raw = LocomoInteractionRenderer(mode="raw_text")
    rendered_raw = renderer_raw.render(inter)
    assert rendered_raw.prompt_user_text == "This is a test utterance."
    assert rendered_raw.history_entry == "This is a test utterance."
    assert rendered_raw.conversation_text == "### User\nThis is a test utterance."

    # 2. speaker_text mode
    renderer_spk = LocomoInteractionRenderer(mode="speaker_text")
    rendered_spk = renderer_spk.render(inter)
    assert rendered_spk.prompt_user_text == "Caroline: This is a test utterance."
    assert rendered_spk.history_entry == "Caroline: This is a test utterance."
    assert rendered_spk.conversation_text == "## Caroline\n\nThis is a test utterance."

    # 3. speaker_caption mode (default)
    renderer_cap = LocomoInteractionRenderer(mode="speaker_caption")
    rendered_cap = renderer_cap.render(inter)
    assert rendered_cap.prompt_user_text == "Caroline: This is a test utterance.\n\nAssociated image caption: A small dog playing with a ball."
    assert rendered_cap.history_entry == "Caroline: This is a test utterance.\n\nAssociated image caption: A small dog playing with a ball."
    assert rendered_cap.conversation_text == "## Caroline\n\nThis is a test utterance.\n\n**Associated image caption:** A small dog playing with a ball."


def test_locomo_rendering_edge_cases():
    dt = datetime(2026, 7, 22, 12, 0)
    
    # Missing speaker fallback
    inter_no_spk = BenchmarkInteraction(
        interaction_id="turn_1",
        source_id="s1",
        session_id="session_1",
        note_date=date(2026, 7, 22),
        note_ordinal=1,
        user_text="Hello",
        assistant_text="",
        occurred_at=dt,
        metadata={"blip_caption": "caption"}
    )
    renderer = LocomoInteractionRenderer(mode="speaker_caption")
    rendered = renderer.render(inter_no_spk)
    assert "Unknown speaker" in rendered.prompt_user_text
    assert rendered.metadata.get("missing_speaker") is True

    # Caption-only turn (text absent)
    inter_no_txt = BenchmarkInteraction(
        interaction_id="turn_1",
        source_id="s1",
        session_id="session_1",
        note_date=date(2026, 7, 22),
        note_ordinal=1,
        user_text="",
        assistant_text="",
        occurred_at=dt,
        metadata={"speaker": "Caroline", "blip_caption": "dog caption"}
    )
    rendered_no_txt = renderer.render(inter_no_txt)
    assert rendered_no_txt.prompt_user_text == "Caroline shared an image.\n\nAssociated image caption: dog caption"
    assert rendered_no_txt.conversation_text == "## Caroline\n\nCaroline shared an image.\n\n**Associated image caption:** dog caption"


def test_locomo_rendering_leakage_safety():
    # Leakage boundary check: check that queries/gold answers never get into prompts
    dt = datetime(2026, 7, 22, 12, 0)
    inter = BenchmarkInteraction(
        interaction_id="turn_1",
        source_id="s1",
        session_id="session_1",
        note_date=date(2026, 7, 22),
        note_ordinal=1,
        user_text="Utterance",
        assistant_text="",
        occurred_at=dt,
        metadata={
            "speaker": "Caroline",
            "gold_answer": "SECRET_GOLD",
            "query": "SECRET_QUERY",
            "evidence_id": "SECRET_EVIDENCE"
        }
    )
    renderer = LocomoInteractionRenderer(mode="speaker_caption")
    rendered = renderer.render(inter)
    
    # Check that metadata fields like gold_answer/query are not leaked into the prompt fields
    for field in (rendered.prompt_user_text, rendered.prompt_assistant_text, rendered.history_entry, rendered.conversation_text):
        assert "SECRET_GOLD" not in field
        assert "SECRET_QUERY" not in field
        assert "SECRET_EVIDENCE" not in field
