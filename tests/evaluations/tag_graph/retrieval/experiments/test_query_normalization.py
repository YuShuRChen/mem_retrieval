from src.evaluations.tag_graph.retrieval.experiments.query_normalization import (
    summarize,
)


def test_summary_reports_paired_coverage_gain_and_candidate_cost() -> None:
    common = {
        "benchmark": "locomo",
        "split": "all",
        "candidate_unit": "session",
        "case_id": "case",
        "query_id": "query",
        "evaluable": True,
        "gold_recall": 0.0,
        "total_units": 10,
        "candidate_fraction": 0.1,
        "removed_fraction": 0.9,
        "zero_candidates": False,
        "elapsed_seconds": 0.01,
    }
    rows = [
        {
            **common,
            "normalization": "exact",
            "candidate_units": 1,
            "any_gold_retained": False,
            "all_gold_retained": False,
        },
        {
            **common,
            "normalization": "plural",
            "candidate_units": 2,
            "candidate_fraction": 0.2,
            "removed_fraction": 0.8,
            "gold_recall": 1.0,
            "any_gold_retained": True,
            "all_gold_retained": True,
        },
    ]

    by_name = {row["normalization"]: row for row in summarize(rows)}
    assert by_name["plural"]["any_gold_gained_vs_exact"] == 1
    assert by_name["plural"]["all_gold_gained_vs_exact"] == 1
    assert by_name["plural"]["mean_added_candidates_vs_exact"] == 1.0
