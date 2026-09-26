import pytest

from src.methods.tag_graph.retrieval.filtering import SessionFeatures
from src.methods.tag_graph.retrieval.tag_candidates import (
    build_tag_nodes,
    candidate_sessions,
    rank_tag_candidates,
)


def _sessions() -> tuple[SessionFeatures, ...]:
    return (
        SessionFeatures(
            "instant-pot", frozenset(), frozenset(), 1,
            faceted_tag_paths=frozenset({
                "what:recommendation/instant_pot/chickpea_tagine/cooking_time",
            }),
        ),
        SessionFeatures(
            "air-fryer", frozenset(), frozenset(), 1,
            faceted_tag_paths=frozenset({
                "what:recommendation/air_fryer/chickpea_snack/cooking_time",
            }),
        ),
        SessionFeatures(
            "second-pot", frozenset(), frozenset(), 1,
            faceted_tag_paths=frozenset({"what:recommendation/instant_pot"}),
        ),
    )


def test_fixed_depth_nodes_expand_to_descendant_sessions() -> None:
    nodes = build_tag_nodes(_sessions())
    candidates = rank_tag_candidates(
        "How do I use my Instant Pot?", nodes,
        strategy="fixed_depth", depth=2, limit=3,
    )
    assert [item.node.node_id for item in candidates] == [
        "what:recommendation/instant_pot",
    ]
    assert candidate_sessions(candidates) == {"instant-pot", "second-pot"}


def test_full_paths_keep_exact_links_and_deepest_backoff_prefers_detail() -> None:
    nodes = build_tag_nodes(_sessions())
    full = rank_tag_candidates(
        "Instant Pot chickpea tagine", nodes, strategy="full_path", limit=5,
    )
    short = next(
        item for item in full
        if item.node.node_id == "what:recommendation/instant_pot"
    )
    assert short.session_ids == {"second-pot"}

    deepest = rank_tag_candidates(
        "Instant Pot chickpea tagine", nodes,
        strategy="deepest_backoff", limit=5,
    )
    assert [item.node.depth for item in deepest] == [4]
    assert candidate_sessions(deepest) == {"instant-pot"}


def test_diverse_selection_uses_distinct_level_two_branches_first() -> None:
    nodes = build_tag_nodes(_sessions())
    candidates = rank_tag_candidates(
        "chickpea cooking time", nodes,
        strategy="mixed", limit=2, diverse=True,
    )
    assert len(candidates) == 2
    assert len({item.node.branch for item in candidates}) == 2


def test_tag_candidate_validation() -> None:
    nodes = build_tag_nodes(_sessions())
    with pytest.raises(ValueError, match="positive depth"):
        rank_tag_candidates("instant pot", nodes, strategy="fixed_depth", limit=1)
    with pytest.raises(ValueError, match="only valid"):
        rank_tag_candidates(
            "instant pot", nodes, strategy="full_path", depth=2, limit=1,
        )
    with pytest.raises(ValueError, match="positive"):
        rank_tag_candidates("instant pot", nodes, strategy="mixed", limit=0)
