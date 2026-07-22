from datetime import date, datetime
import pytest

from src.evaluations.benchmarking.contracts import BenchmarkInteraction
from src.evaluations.benchmarking.interaction_rendering import (
    DefaultInteractionRenderer,
    RenderedInteraction,
)


def test_default_interaction_renderer_basic():
    renderer = DefaultInteractionRenderer()
    assert renderer.name == "default"

    # 1. Standard user-assistant turn
    dt = datetime(2026, 7, 22, 12, 0)
    inter1 = BenchmarkInteraction(
        interaction_id="turn_001",
        source_id="s1",
        occurred_at=dt,
        session_id="session_A",
        note_date=date(2026, 7, 22),
        note_ordinal=1,
        user_text="Hello, how can I help you?",
        assistant_text="I am looking for a bicycle."
    )
    rendered = renderer.render(inter1)
    
    assert isinstance(rendered, RenderedInteraction)
    assert rendered.prompt_user_text == "Hello, how can I help you?"
    assert rendered.prompt_assistant_text == "I am looking for a bicycle."
    assert rendered.history_entry == "User: Hello, how can I help you?\nAssistant: I am looking for a bicycle."
    assert rendered.conversation_text == "### User\nHello, how can I help you?\n\n---\n\n### Assistant\nI am looking for a bicycle."
    assert rendered.metadata == {"renderer": "default"}

    # 2. User-only turn (empty assistant)
    inter2 = BenchmarkInteraction(
        interaction_id="turn_002",
        source_id="s2",
        occurred_at=dt,
        session_id="session_A",
        note_date=date(2026, 7, 22),
        note_ordinal=2,
        user_text="Just user text",
        assistant_text=""
    )
    rendered2 = renderer.render(inter2)
    assert rendered2.prompt_assistant_text == ""
    assert rendered2.history_entry == "User: Just user text\nAssistant: "
    assert rendered2.conversation_text == "### User\nJust user text"

    # 3. Frozen rendered object check
    with pytest.raises(AttributeError):
        # Should raise error since it is frozen
        rendered2.prompt_user_text = "new text"  # type: ignore

    # 4. Input remains unchanged
    assert inter2.user_text == "Just user text"

    # 5. Deterministic repeated rendering
    rendered_dup = renderer.render(inter2)
    assert rendered2 == rendered_dup
