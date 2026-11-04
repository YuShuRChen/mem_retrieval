from src.evaluations.tag_graph.retrieval.experiments.filter_recovery_audit import (
    recovery_pools,
)


def test_recovery_pools_only_add_label_free_channels() -> None:
    pools = recovery_pools(
        standard=frozenset({"base"}),
        body_overlap=frozenset({"body"}),
        dense_scores={"base": 0.1, "dense": 0.9, "body": 0.2},
        idf_scores={"base": 0.0, "dense": 0.0, "body": 1.0},
        facets=frozenset({"facet"}),
    )

    assert pools["standard_top96"] == frozenset({"base"})
    assert pools["standard_plus_body_overlap"] == frozenset({"base", "body"})
    assert pools["standard_plus_query_facets"] == frozenset({"base", "facet"})
    assert pools["standard_plus_global_dense_top4"] == frozenset(
        {"base", "dense", "body"}
    )
    assert pools["standard_plus_body_overlap_global_dense_top4"] == frozenset(
        {"base", "dense", "body"}
    )
