import numpy as np

from src.methods.tag_graph.retrieval.compact_filtering import CompactDenseTagIndex
from src.methods.tag_graph.retrieval.dense_tag_matching import (
    readable_full_path,
    readable_levels,
)
from src.methods.tag_graph.retrieval.graded_filtering import (
    SYSTEMATIC_TIER_STRATEGIES,
    UNIVERSAL_TIER_STRATEGY,
    graded_filter_scores,
)
from src.methods.tag_graph.retrieval.tag_candidates import TagNode


def _node(node_id: str, path: str, unit_id: str) -> TagNode:
    return TagNode(
        node_id=node_id,
        facet="what",
        path=path,
        depth=len(path.split("/")),
        tokens=frozenset(path.split("/")),
        exact_session_ids=frozenset({unit_id}),
        descendant_session_ids=frozenset({unit_id}),
    )


def test_depth_bonus_prefers_a_deeper_matching_level() -> None:
    shallow = _node("what:person/john", "person/john", "shallow")
    deep = _node("what:event/dinner", "event/dinner", "deep")
    embeddings = {
        readable_full_path(shallow): np.asarray([0.5, 0.5], dtype=np.float32),
        readable_full_path(deep): np.asarray([0.5, 0.5], dtype=np.float32),
        readable_levels(shallow)[0]: np.asarray([1.0, 0.0], dtype=np.float32),
        readable_levels(shallow)[1]: np.asarray([0.0, 1.0], dtype=np.float32),
        readable_levels(deep)[0]: np.asarray([0.0, 1.0], dtype=np.float32),
        readable_levels(deep)[1]: np.asarray([1.0, 0.0], dtype=np.float32),
    }
    index = CompactDenseTagIndex.build(
        (shallow, deep), embeddings, total_units=2
    )

    scores = graded_filter_scores(
        index=index,
        unit_ids=("shallow", "deep"),
        query="What happened at dinner?",
        query_embedding=np.asarray([1.0, 0.0], dtype=np.float32),
        content_query_embedding=np.asarray([1.0, 0.0], dtype=np.float32),
        lexical_ids=frozenset(),
        body_idf_scores={},
        body_dense_scores={},
    )

    assert scores["level_max"]["shallow"] == scores["level_max"]["deep"]
    assert scores["depth_bonus"]["deep"] > scores["depth_bonus"]["shallow"]


def test_all_signals_rewards_independent_lexical_and_body_support() -> None:
    node = _node("what:event/dinner", "event/dinner", "supported")
    other = _node("what:event/lunch", "event/lunch", "unsupported")
    embeddings = {}
    for value in (node, other):
        embeddings[readable_full_path(value)] = np.asarray(
            [0.6, 0.8], dtype=np.float32
        )
        for level in readable_levels(value):
            embeddings[level] = np.asarray([0.6, 0.8], dtype=np.float32)
    index = CompactDenseTagIndex.build((node, other), embeddings, total_units=2)

    scores = graded_filter_scores(
        index=index,
        unit_ids=("supported", "unsupported"),
        query="What happened?",
        query_embedding=np.asarray([1.0, 0.0], dtype=np.float32),
        content_query_embedding=np.asarray([1.0, 0.0], dtype=np.float32),
        lexical_ids=frozenset({"supported"}),
        body_idf_scores={"supported": 1.0, "unsupported": 0.0},
        body_dense_scores={"supported": 0.5, "unsupported": 0.0},
    )

    assert scores["all_signals"]["supported"] > scores["all_signals"]["unsupported"]


def test_full_path_tier_outranks_a_stronger_isolated_level() -> None:
    path_match = _node("what:event/dinner", "event/dinner", "path")
    isolated = _node("what:person/john", "person/john", "isolated")
    embeddings = {
        readable_full_path(path_match): np.asarray([0.20, 0.98], dtype=np.float32),
        readable_levels(path_match)[0]: np.asarray([0.16, 0.99], dtype=np.float32),
        readable_levels(path_match)[1]: np.asarray([0.16, 0.99], dtype=np.float32),
        readable_full_path(isolated): np.asarray([0.10, 0.99], dtype=np.float32),
        readable_levels(isolated)[0]: np.asarray([0.90, 0.44], dtype=np.float32),
        readable_levels(isolated)[1]: np.asarray([0.05, 0.99], dtype=np.float32),
    }
    index = CompactDenseTagIndex.build(
        (path_match, isolated), embeddings, total_units=2
    )

    scores = graded_filter_scores(
        index=index,
        unit_ids=("path", "isolated"),
        query="Who had dinner?",
        query_embedding=np.asarray([1.0, 0.0], dtype=np.float32),
        content_query_embedding=np.asarray([1.0, 0.0], dtype=np.float32),
        lexical_ids=frozenset(),
        body_idf_scores={},
        body_dense_scores={},
    )

    assert scores["level_max"]["isolated"] > scores["level_max"]["path"]
    assert scores["tier_full_first"]["path"] > scores["tier_full_first"]["isolated"]
    assert len(SYSTEMATIC_TIER_STRATEGIES) == 60
    assert all(strategy in scores for strategy in SYSTEMATIC_TIER_STRATEGIES)
    assert UNIVERSAL_TIER_STRATEGY == "grid_t25_full_first_all_signals"
    assert (
        scores["grid_t20_full_first_native"]["path"]
        > scores["grid_t20_full_first_native"]["isolated"]
    )
