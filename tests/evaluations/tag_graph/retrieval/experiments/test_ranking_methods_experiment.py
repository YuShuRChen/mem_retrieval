import pytest

from src.evaluations.tag_graph.retrieval.experiments.ranking_methods import (
    GRAPH_METHODS,
    GraphCondition,
    _score_condition,
    build_conditions,
    select_condition,
)


def test_note_level_graph_sweep_is_unique_and_keeps_adaptive_once():
    conditions = build_conditions()
    names = [condition.name for condition in conditions]

    assert len(conditions) == len(set(names)) == 73
    assert [method.name for method in GRAPH_METHODS].count("adaptive_diffusion") == 1
    assert "experiment5_selected" in names
    assert "localized_full_specificity" in names
    assert "localized_direct_only" in names
    assert "localized_direct_ancestor" in names
    assert "localized_direct_descendant" in names
    assert "experiment5_plus_adaptive_diffusion_25" in names
    assert "rrf_experiment5_adaptive_diffusion" in names


def test_score_condition_fuses_graph_without_changing_unit_set():
    baseline = {"a": 1.0, "b": 0.0}
    graph = {"adaptive_diffusion": {"a": 0.0, "b": 1.0}}
    condition = GraphCondition(
        "fusion",
        "weighted_graph_fusion",
        graph_method="adaptive_diffusion",
        graph_weight=.25,
        fusion="weighted",
    )

    assert _score_condition(condition, baseline, graph) == pytest.approx({
        "a": .75,
        "b": .25,
    })


def test_selection_uses_development_token_coverage_first():
    rows = [
        {
            "benchmark": benchmark,
            "condition": condition,
            "evaluation_split": "development",
            "hit_tokens_2048": hit,
            "recall_tokens_2048": recall,
                "all_gold_tokens_2048": recall,
            "note_mrr_at_20": mrr,
            "note_hit_at_5": mrr,
        }
        for benchmark in ("atant", "locomo")
        for condition, hit, recall, mrr in (
            ("experiment5_selected", .90, .80, .90),
            ("graph_fusion", .95, .70, .70),
        )
    ]

    selected, macro = select_condition(rows)

    assert selected == "graph_fusion"
    assert len(macro) == 2
