from src.evaluations.tag_graph.retrieval.experiments.joint_filter_selection import (
    _joint_rows,
    select_joint_policy,
)


def test_joint_selection_optimizes_worst_model_and_prefers_full_path_first() -> None:
    rows = {
        "a": [
            {
                "candidate_pool": "pool",
                "strategy": "grid_t25_body_before_single_all_signals",
                "macro_pool_every_gold": "1.0",
                "macro_every_gold_curve_auc": "0.8",
                "macro_mean_required_fraction": "0.2",
                "macro_candidate_fraction": "0.7",
            },
            {
                "candidate_pool": "pool",
                "strategy": "grid_t25_full_first_all_signals",
                "macro_pool_every_gold": "1.0",
                "macro_every_gold_curve_auc": "0.8",
                "macro_mean_required_fraction": "0.2",
                "macro_candidate_fraction": "0.7",
            },
        ],
        "b": [
            {
                "candidate_pool": "pool",
                "strategy": "grid_t25_body_before_single_all_signals",
                "macro_pool_every_gold": "1.0",
                "macro_every_gold_curve_auc": "0.8",
                "macro_mean_required_fraction": "0.2",
                "macro_candidate_fraction": "0.7",
            },
            {
                "candidate_pool": "pool",
                "strategy": "grid_t25_full_first_all_signals",
                "macro_pool_every_gold": "1.0",
                "macro_every_gold_curve_auc": "0.8",
                "macro_mean_required_fraction": "0.2",
                "macro_candidate_fraction": "0.7",
            },
        ],
    }

    selected = select_joint_policy(_joint_rows(rows), pool="pool")

    assert selected["strategy"] == "grid_t25_full_first_all_signals"


def test_joint_selection_protects_the_worse_model_before_mean_auc() -> None:
    rows = {
        "a": [
            {
                "candidate_pool": "pool",
                "strategy": "safe",
                "macro_pool_every_gold": "1.0",
                "macro_every_gold_curve_auc": "0.7",
                "macro_mean_required_fraction": "0.3",
                "macro_candidate_fraction": "0.8",
            },
            {
                "candidate_pool": "pool",
                "strategy": "risky",
                "macro_pool_every_gold": "1.0",
                "macro_every_gold_curve_auc": "0.99",
                "macro_mean_required_fraction": "0.1",
                "macro_candidate_fraction": "0.5",
            },
        ],
        "b": [
            {
                "candidate_pool": "pool",
                "strategy": "safe",
                "macro_pool_every_gold": "1.0",
                "macro_every_gold_curve_auc": "0.7",
                "macro_mean_required_fraction": "0.3",
                "macro_candidate_fraction": "0.8",
            },
            {
                "candidate_pool": "pool",
                "strategy": "risky",
                "macro_pool_every_gold": "0.99",
                "macro_every_gold_curve_auc": "0.99",
                "macro_mean_required_fraction": "0.1",
                "macro_candidate_fraction": "0.5",
            },
        ],
    }

    selected = select_joint_policy(_joint_rows(rows), pool="pool")

    assert selected["strategy"] == "safe"
