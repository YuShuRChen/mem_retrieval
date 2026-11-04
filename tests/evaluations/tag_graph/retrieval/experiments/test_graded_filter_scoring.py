from src.evaluations.tag_graph.retrieval.experiments.graded_filter_scoring import (
    _rank_metrics,
)


def test_rank_metrics_reports_last_gold_and_tie_aware_cutoff() -> None:
    metrics = _rank_metrics(
        {"g1": 0.9, "n1": 0.8, "g2": 0.7, "n2": 0.7, "n3": 0.1},
        gold=frozenset({"g1", "g2"}),
    )

    assert metrics["last_gold_rank"] == 3
    assert metrics["last_gold_fraction"] == 0.6
    assert metrics["tie_aware_required_notes"] == 4
    assert metrics["tie_aware_required_fraction"] == 0.8
    assert metrics["every_gold_p060"] is True
    assert metrics["every_gold_p040"] is False
