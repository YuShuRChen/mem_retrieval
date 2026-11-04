from datetime import datetime

import pytest

from src.benchmarks.contracts import BenchmarkCase, BenchmarkInteraction
from src.evaluations.evaluation.document_views import build_document_view


def _case():
    return BenchmarkCase(
        benchmark="example",
        case_id="case-1",
        display_name="Example",
        interactions=(
            BenchmarkInteraction(
                interaction_id="i1",
                source_id="source-1",
                session_id="session-a",
                user_text="Where did I shop?",
                assistant_text="You went to Target.",
                occurred_at=datetime(2026, 1, 1, 10),
                note_date=datetime(2026, 1, 1).date(),
            ),
            BenchmarkInteraction(
                interaction_id="i2",
                source_id="source-2",
                session_id="session-a",
                user_text="What did I buy?",
                assistant_text="Coffee creamer.",
                occurred_at=datetime(2026, 1, 1, 11),
                note_date=datetime(2026, 1, 1).date(),
            ),
            BenchmarkInteraction(
                interaction_id="i3",
                source_id="source-3",
                session_id="session-b",
                user_text="I went hiking.",
                assistant_text="",
                occurred_at=datetime(2026, 1, 2, 9),
                note_date=datetime(2026, 1, 2).date(),
            ),
        ),
    )


def test_raw_turn_view_preserves_roles_and_provenance():
    documents = build_document_view(_case(), view="raw-turn")

    assert [document.document_id for document in documents] == ["i1", "i2", "i3"]
    assert documents[0].text == "User: Where did I shop?\nAssistant: You went to Target."
    assert documents[0].source_ids == ("source-1",)
    assert documents[0].interaction_ids == ("i1",)
    assert documents[0].metadata["document_view"] == "raw_turn"


def test_raw_session_view_groups_turns_without_generated_content():
    documents = build_document_view(_case(), view="raw_session")

    assert [document.document_id for document in documents] == [
        "session:session-a",
        "session:session-b",
    ]
    assert documents[0].source_ids == ("source-1", "source-2")
    assert documents[0].interaction_ids == ("i1", "i2")
    assert "[Turn 1]" in documents[0].text
    assert "Coffee creamer" in documents[0].text
    assert "#" not in documents[0].text
    assert documents[0].metadata["turn_count"] == 2


def test_unknown_document_view_is_rejected():
    with pytest.raises(ValueError, match="Unknown document view"):
        build_document_view(_case(), view="future")
