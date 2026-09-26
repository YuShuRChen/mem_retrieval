import pytest

from src.methods.tag_graph.retrieval.filtering import SessionFeatures, filter_tokens
from src.methods.tag_graph.retrieval.ranking import SessionRanker


def test_ranker_uses_full_corpus_scores_for_each_filter_subset() -> None:
    sessions = (
        SessionFeatures("gold", filter_tokens("museum visit"), filter_tokens("museum"), 1),
        SessionFeatures("distractor", filter_tokens("museum"), frozenset(), 1),
        SessionFeatures("other", filter_tokens("orchard"), frozenset(), 1),
    )
    ranker = SessionRanker(sessions)
    scores = ranker.score_all("Which museums did I visit?")

    assert scores["gold"] > scores["distractor"] > scores["other"]
    assert ranker.rank(scores, {"gold", "distractor", "other"}) == (
        "gold", "distractor", "other",
    )
    assert ranker.rank(scores, {"distractor", "other"}) == ("distractor", "other")
    assert SessionRanker(sessions, normalization="exact").score_all("museums")["gold"] == 0


def test_ranker_keeps_zero_score_candidates_and_validates_ids() -> None:
    session = SessionFeatures("one", frozenset(), frozenset(), 1)
    ranker = SessionRanker((session,))
    assert ranker.rank(ranker.score_all("unknown"), {"one"}) == ("one",)
    with pytest.raises(ValueError, match="Unknown candidate"):
        ranker.rank(ranker.score_all("unknown"), {"missing"})
    with pytest.raises(ValueError, match="unique"):
        SessionRanker((session, session))


def test_tag_bonus_is_soft_and_zero_matches_base_ranking() -> None:
    scores = {"body": 1.0, "tag": 0.9, "other": 0.2}
    candidates = {"body", "tag", "other"}
    assert SessionRanker.rank_with_tag_bonus(scores, candidates, {"tag"}, bonus=0) == (
        "body", "tag", "other",
    )
    assert SessionRanker.rank_with_tag_bonus(scores, candidates, {"tag"}, bonus=0.05) == (
        "body", "tag", "other",
    )
    assert SessionRanker.rank_with_tag_bonus(scores, candidates, {"tag"}, bonus=0.2) == (
        "tag", "body", "other",
    )
    assert SessionRanker.rank_with_tag_bonus(scores, {"tag", "other"}, {"tag"}, bonus=0.2) == (
        "tag", "other",
    )
    assert SessionRanker.rank_with_tag_bonus(scores, candidates, {"other"}, bonus=1.2)[0] == "other"
    with pytest.raises(ValueError, match="nonnegative"):
        SessionRanker.rank_with_tag_bonus(scores, candidates, {"tag"}, bonus=-0.1)
