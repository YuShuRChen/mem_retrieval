from __future__ import annotations

from datetime import datetime

import pytest

from src.methods.tag_graph.retrieval.note_ranking import (
    aggregate_session_scores,
    add_session_prior,
    answer_bearing_score,
    pack_token_budget,
    rank_notes,
    temporal_support_score,
)
from src.methods.tag_graph.retrieval.ranking_signals import RankingDocument


def test_answer_bearing_score_detects_question_only_note() -> None:
    assert answer_bearing_score("### User\nWhat's my dog's name again?") == 0.0
    assert answer_bearing_score("### User\nMy dog's name is Pepper.") == 1.0
    assert answer_bearing_score(
        "### User\nWhat's my dog's name?\n### Assistant\nHer name is Pepper."
    ) == 1.0


def test_temporal_support_uses_when_tags_and_relative_words() -> None:
    document = RankingDocument(
        "n1", "I went to the festival last year.",
        frozenset({"last_year"}), frozenset({"when:last_year"}),
        datetime(2024, 1, 1),
    )

    assert temporal_support_score("When was the festival?", document) > 0
    assert temporal_support_score("Which festival was it?", document) == 0


def test_note_session_strategies_are_explicit() -> None:
    scores = {"a1": 1.0, "a2": 0.9, "b1": 0.8, "b2": 0.1}
    sessions = {"a1": "a", "a2": "a", "b1": "b", "b2": "b"}

    assert rank_notes(scores, sessions, strategy="note_first")[:3] == (
        "a1", "a2", "b1"
    )
    assert rank_notes(scores, sessions, strategy="session_diverse")[:3] == (
        "a1", "b1", "a2"
    )
    assert rank_notes(scores, sessions, strategy="session_first") == (
        "a1", "a2", "b1", "b2"
    )


def test_session_prior_and_token_packing() -> None:
    scores = {"a1": 1.0, "a2": 0.2, "b1": 0.7}
    sessions = {"a1": "a", "a2": "a", "b1": "b"}
    hybrid = add_session_prior(scores, sessions, weight=0.5)

    assert hybrid["a2"] > scores["a2"]
    assert aggregate_session_scores(scores, sessions, mode="top3_mean") == {
        "a": 0.6,
        "b": 0.7,
    }
    assert pack_token_budget(("a1", "b1", "a2"), {
        "a1": 4, "b1": 5, "a2": 3,
    }, 8) == ("a1", "a2")
    with pytest.raises(ValueError, match="positive"):
        pack_token_budget(("a1",), {"a1": 4}, 0)
