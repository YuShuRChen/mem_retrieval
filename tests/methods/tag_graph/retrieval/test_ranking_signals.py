from datetime import datetime

from src.methods.tag_graph.retrieval.filtering import FusedCandidate
from src.methods.tag_graph.retrieval.ranking_signals import (
    RankingDocument,
    RankingSignalExtractor,
    normalize_signals,
    rank_candidates,
    rank_candidates_diverse,
    weighted_scores,
)


def _documents() -> tuple[RankingDocument, ...]:
    return (
        RankingDocument(
            "old",
            "My therapist assigned a breathing exercise for homework.",
            frozenset({"health/therapy/cbt/homework"}),
            frozenset({"what:health/therapy/cbt/homework"}),
            datetime(2024, 1, 1),
        ),
        RankingDocument(
            "new",
            "I discussed dinner after therapy.",
            frozenset({"health/therapy/session"}),
            frozenset({"what:health/therapy/session"}),
            datetime(2024, 2, 1),
        ),
    )


def _provenance() -> dict[str, FusedCandidate]:
    return {
        "old": FusedCandidate("old", True, True, False, 1),
        "new": FusedCandidate("new", False, True, False, 2),
    }


def test_scores_text_tags_specificity_and_provenance() -> None:
    scores = RankingSignalExtractor(_documents()).score_query(
        "What homework did my therapist assign?", _provenance()
    )

    assert scores["old"].body_idf > scores["new"].body_idf
    assert scores["old"].bm25 > scores["new"].bm25
    assert scores["old"].tag_specificity > scores["new"].tag_specificity
    assert scores["old"].source_priority > scores["new"].source_priority


def test_recency_is_only_directional_when_query_requests_time_direction() -> None:
    extractor = RankingSignalExtractor(_documents())

    neutral = extractor.score_query("What did I discuss?", _provenance())
    latest = extractor.score_query("What did I discuss most recently?", _provenance())
    first = extractor.score_query("What did I discuss first?", _provenance())

    assert neutral["old"].query_recency == neutral["new"].query_recency == 0
    assert latest["new"].query_recency > latest["old"].query_recency
    assert first["old"].query_recency > first["new"].query_recency


def test_normalized_weighted_ranking_is_deterministic() -> None:
    raw = RankingSignalExtractor(_documents()).score_query(
        "What homework did my therapist assign?", _provenance()
    )
    combined = weighted_scores(
        normalize_signals(raw), {"body_idf": 0.5, "tag_idf": 0.5}
    )

    assert rank_candidates(combined, {"new", "old"})[0] == "old"


def test_structured_signals_capture_entities_dates_proximity_and_updates() -> None:
    scores = RankingSignalExtractor(_documents()).score_query(
        "What therapist homework was discussed in January 2024?", _provenance()
    )

    assert scores["old"].date_match > scores["new"].date_match
    assert scores["old"].concept_proximity > scores["new"].concept_proximity

    named = RankingSignalExtractor(_documents()).score_query(
        "What did Tallulah discuss?", _provenance()
    )
    assert named["old"].entity_match == named["new"].entity_match == 0


def test_diversity_penalty_can_move_a_duplicate_below_distinct_evidence() -> None:
    scores = {"a": 1.0, "duplicate": .95, "distinct": .90}
    signatures = {
        "a": frozenset({"therapy", "homework"}),
        "duplicate": frozenset({"therapy", "homework"}),
        "distinct": frozenset({"party", "venue"}),
    }

    ranked = rank_candidates_diverse(
        scores, scores, signatures, penalty=.20
    )

    assert ranked == ("a", "distinct", "duplicate")
