from src.evaluations.tag_graph.retrieval.experiments.ranking_features import (
    _metrics,
    build_conditions,
    build_weight_grid_conditions,
    select_condition,
)


def test_conditions_include_single_signals_and_weight_sweeps() -> None:
    conditions = {condition.name: condition for condition in build_conditions()}

    assert conditions["bm25"].weights == {"bm25": 1.0}
    assert conditions["body50_tag50"].weights == {
        "body_idf": 0.5,
        "tag_idf": 0.5,
    }
    assert conditions["balanced_recency10"].selectable is False
    assert conditions["balanced_query_recency10"].selectable is True
    assert conditions["entity_match"].weights == {"entity_match": 1.0}
    assert conditions["balanced_source25_diversity10"].diversity_penalty == .10


def test_systematic_grid_covers_zero_and_nonzero_signal_groups() -> None:
    grid = build_weight_grid_conditions()

    assert grid
    assert any("source_priority" not in condition.weights for condition in grid)
    assert any("source_priority" in condition.weights for condition in grid)
    assert any("entity_match" in condition.weights for condition in grid)
    assert any("query_recency" in condition.weights for condition in grid)
    assert all(abs(sum(condition.weights.values()) - 1) < 1e-9 for condition in grid)


def test_metrics_use_first_gold_and_all_gold_at_five() -> None:
    metrics = _metrics(("wrong", "gold-a", "wrong-2", "gold-b"), frozenset({"gold-a", "gold-b"}))

    assert metrics["first_gold_rank"] == 2
    assert metrics["mrr_at_5"] == 0.5
    assert metrics["hit_at_1"] is False
    assert metrics["hit_at_5"] is True
    assert metrics["recall_at_5"] == 1.0
    assert metrics["all_gold_at_5"] is True


def test_selection_uses_macro_development_mrr() -> None:
    conditions = build_conditions()
    rows = [
        {"benchmark": "atant", "condition": "bm25", "evaluation_split": "development", "mrr_at_5": .8, "recall_at_5": .9, "hit_at_1": .7},
        {"benchmark": "locomo", "condition": "bm25", "evaluation_split": "development", "mrr_at_5": .6, "recall_at_5": .9, "hit_at_1": .5},
        {"benchmark": "atant", "condition": "tag_idf", "evaluation_split": "development", "mrr_at_5": .7, "recall_at_5": .9, "hit_at_1": .6},
        {"benchmark": "locomo", "condition": "tag_idf", "evaluation_split": "development", "mrr_at_5": .5, "recall_at_5": .9, "hit_at_1": .4},
    ]

    selected, macro = select_condition(rows, conditions)

    assert selected == "bm25"
    assert next(row for row in macro if row["condition"] == "bm25")["macro_mrr_at_5"] == .7


def test_selection_prefers_smaller_source_prior_after_exact_metric_tie() -> None:
    conditions = build_conditions()
    rows = [
        {
            "benchmark": benchmark,
            "condition": condition,
            "evaluation_split": "development",
            "mrr_at_5": .8,
            "recall_at_5": .9,
            "hit_at_1": .7,
        }
        for benchmark in ("atant", "locomo", "longmemeval")
        for condition in ("balanced_source25", "balanced_source50")
    ]

    selected, _ = select_condition(rows, conditions)

    assert selected == "balanced_source25"
