import pytest

from src.methods.tag_graph.retrieval.context_packing import (
    order_for_context,
    pack_context,
)


def test_round_robin_preserves_within_session_rank():
    ranked = ("a1", "a2", "b1", "a3", "b2")
    sessions = {"a1": "a", "a2": "a", "a3": "a", "b1": "b", "b2": "b"}
    scores = {note: 1 - index / 10 for index, note in enumerate(ranked)}

    assert order_for_context(
        ranked, scores, sessions, strategy="session_round_robin"
    ) == ("a1", "b1", "a2", "b2", "a3")


def test_soft_diversity_can_promote_another_session():
    ranked = ("a1", "a2", "b1")
    sessions = {"a1": "a", "a2": "a", "b1": "b"}
    scores = {"a1": 1.0, "a2": .95, "b1": .90}

    assert order_for_context(
        ranked,
        scores,
        sessions,
        strategy="soft_session_diversity",
        session_penalty=.10,
    ) == ("a1", "b1", "a2")


def test_pack_context_respects_budget_and_session_cap():
    ranked = ("a1", "a2", "b1", "c1")
    tokens = {note: 100 for note in ranked}
    sessions = {"a1": "a", "a2": "a", "b1": "b", "c1": "c"}

    assert pack_context(ranked, tokens, sessions, 250) == ("a1", "a2")
    assert pack_context(
        ranked, tokens, sessions, 250, max_notes_per_session=1
    ) == ("a1", "b1")


@pytest.mark.parametrize("budget", (0, -1))
def test_pack_context_rejects_invalid_budget(budget):
    with pytest.raises(ValueError):
        pack_context((), {}, {}, budget)
