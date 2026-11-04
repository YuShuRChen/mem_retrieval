from src.evaluations.tag_graph.retrieval.experiments.failure_analysis import (
    classify_failure,
    question_type_summary,
)


def test_failure_classification_separates_budget_and_ranking():
    assert classify_failure(
        first_rank=30, recovered_at_4096=True, minimum_gold_tokens=200
    ).outcome == "recovered_by_4096"
    assert classify_failure(
        first_rank=15, recovered_at_4096=False, minimum_gold_tokens=200
    ).outcome == "top20_displaced_by_token_cost"
    assert classify_failure(
        first_rank=80, recovered_at_4096=False, minimum_gold_tokens=200
    ).outcome == "ranked_below_4096_context"
    assert classify_failure(
        first_rank=1, recovered_at_4096=False, minimum_gold_tokens=3000
    ).outcome == "gold_note_exceeds_budget"


def test_question_type_summary_reports_denominator_and_miss_rate():
    rows = [
        {
            "question_type": "3",
            "first_gold_rank": 40,
            "recovered_at_4096": True,
            "zero_lexical_overlap": False,
        },
        {
            "question_type": "3",
            "first_gold_rank": 60,
            "recovered_at_4096": False,
            "zero_lexical_overlap": True,
        },
    ]

    summary = question_type_summary(
        rows, {"question_type_totals": {"3": 8}}
    )[0]

    assert summary["evaluable_queries"] == 8
    assert summary["misses"] == 2
    assert summary["miss_rate"] == 0.25
