import numpy as np

from src.evaluations.tag_graph.retrieval.experiments.tier_filter_matrix import (
    MATRIX_SCORE_STRATEGIES,
    _core_pool,
    _MatrixAggregate,
    _pool_rank_metrics,
)


def test_missing_gold_is_never_recovered_outside_candidate_pool() -> None:
    metrics = _pool_rank_metrics(
        {"gold": 1.0, "candidate": 0.5},
        candidates=frozenset({"candidate"}),
        gold=frozenset({"gold"}),
        total_notes=2,
    )

    assert metrics["pool_every_gold"] is False
    assert metrics["tie_aware_required_fraction"] == 1.0
    assert metrics["every_gold_p100"] is False


def test_vectorized_matrix_keeps_candidate_recall_separate_from_score() -> None:
    aggregate = _MatrixAggregate(("complete", "missing"), ("score",))
    aggregate.update(
        unit_ids=("gold", "other"),
        pools={
            "complete": frozenset({"gold", "other"}),
            "missing": frozenset({"other"}),
        },
        scores={"score": {"gold": 0.5, "other": 1.0}},
        gold=frozenset({"gold"}),
    )
    rows = aggregate.summaries(scope="evaluation", benchmark="fixture")
    by_pool = {row["candidate_pool"]: row for row in rows}

    assert np.isclose(by_pool["complete"]["mean_pool_every_gold"], 1.0)
    assert np.isclose(by_pool["complete"]["mean_tie_aware_required_fraction"], 1.0)
    assert np.isclose(by_pool["missing"]["mean_pool_every_gold"], 0.0)
    assert np.isclose(by_pool["missing"]["mean_every_gold_p100"], 0.0)


def test_core_matrix_keeps_every_filter_family() -> None:
    assert _core_pool("ceiling::all_notes")
    assert _core_pool("exp3::any_full15::union_body_o1")
    assert _core_pool("exp4::every_level15::tags__siblings_h1")
    assert _core_pool("compact::current_body_fringe_dense_top96")
    assert not _core_pool("compact::adaptive_full_path_t25_idf_top4_conf45")
    assert len(MATRIX_SCORE_STRATEGIES) == 63
