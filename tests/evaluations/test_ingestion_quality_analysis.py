from src.evaluations.ingestion_quality import ParsedNoteRecord, _percent
from src.evaluations.ingestion_retrieval_attribution import (
    _metric_summary,
    _rank,
    _retrieved_ids,
)


def test_semantic_tag_tokens_remove_generic_taxonomy_words():
    note = ParsedNoteRecord(
        source_id="D1:1",
        filename="note.md",
        body="source",
        tags=(("what", "preference/media/science_fiction"),),
    )

    assert note.semantic_tag_tokens == frozenset({"media", "science", "fiction"})


def test_percent_handles_empty_denominator():
    assert _percent(5, 0) == 0.0
    assert _percent(1, 4) == 25.0


def test_retrieved_ids_and_rank_use_serialized_source_ids():
    row = {"session_1": "D2:3", "session_2": "D1:4", "session_3": ""}

    ids = _retrieved_ids(row, depth=3)

    assert ids == ["D2:3", "D1:4"]
    assert _rank(ids, {"D1:4"}) == 2
    assert _rank(ids, {"D9:9"}) is None


def test_metric_summary_counts_unretrieved_questions_as_misses():
    summary = _metric_summary(
        [
            {"tag_rank": 1},
            {"tag_rank": 8},
            {"tag_rank": None},
        ]
    )

    assert summary["hit_at_1_pct"] == 100 / 3
    assert summary["hit_at_5_pct"] == 100 / 3
    assert summary["hit_at_10_pct"] == 200 / 3
    assert summary["mrr_at_40"] == (1 + 1 / 8) / 3
