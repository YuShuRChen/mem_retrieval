from src.methods.tag_graph.retrieval.evidence_concentration import (
    build_evidence_concentration_context,
    rerank_for_evidence_concentration,
)
from src.methods.tag_graph.retrieval.ranking_signals import RankingDocument


def _document(note_id: str, text: str, *tags: str) -> RankingDocument:
    return RankingDocument(
        unit_id=note_id,
        body_text=text,
        tag_paths=frozenset(tags),
        faceted_tag_paths=frozenset(),
    )


def test_duplicate_penalty_moves_complementary_note_ahead() -> None:
    documents = (
        _document("primary", "Alice attends yoga on Tuesday."),
        _document("duplicate", "Alice attends yoga on Tuesday."),
        _document("complement", "Alice attends swimming on Friday."),
    )
    context = build_evidence_concentration_context(
        "Which days does Alice exercise?", documents
    )

    ranked = rerank_for_evidence_concentration(
        {"primary": 1.0, "duplicate": 0.9, "complement": 0.85},
        {"primary": "s1", "duplicate": "s2", "complement": "s3"},
        context,
        duplicate_penalty=0.2,
    )

    assert ranked == ("primary", "complement", "duplicate")


def test_aspect_bonus_promotes_uncovered_query_term() -> None:
    documents = (
        _document("person", "Alice discussed the trip."),
        _document("noise", "Alice discussed dinner."),
        _document("date", "The trip will begin Friday."),
    )
    context = build_evidence_concentration_context(
        "When does Alice's trip begin?", documents
    )

    ranked = rerank_for_evidence_concentration(
        {"person": 1.0, "noise": 0.9, "date": 0.86},
        {"person": "s1", "noise": "s2", "date": "s3"},
        context,
        aspect_coverage_bonus=0.2,
    )

    assert ranked[:2] == ("person", "date")


def test_reranker_preserves_complete_candidate_order_after_depth() -> None:
    documents = tuple(_document(str(index), f"fact {index}") for index in range(5))
    context = build_evidence_concentration_context("fact", documents)

    ranked = rerank_for_evidence_concentration(
        {str(index): float(5 - index) for index in range(5)},
        {str(index): "session" for index in range(5)},
        context,
        session_repeat_penalty=0.1,
        depth=2,
    )

    assert set(ranked) == {"0", "1", "2", "3", "4"}
    assert len(ranked) == 5
