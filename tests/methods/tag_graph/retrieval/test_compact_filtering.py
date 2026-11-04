import numpy as np

from src.methods.tag_graph.retrieval.compact_filtering import (
    CompactDenseTagIndex,
    body_fringe_recovery_candidates,
    conservative_recovery_candidates,
    high_recall_filter_candidates,
    idf_body_scores,
    top_positive_ids,
)
from src.methods.tag_graph.retrieval.dense_tag_matching import (
    readable_full_path,
    readable_levels,
)
from src.methods.tag_graph.retrieval.filtering import SessionFeatures
from src.methods.tag_graph.retrieval.tag_candidates import TagNode


def _node(node_id: str, facet: str, path: str, unit_id: str) -> TagNode:
    return TagNode(
        node_id=node_id,
        facet=facet,
        path=path,
        depth=len(path.split("/")),
        tokens=frozenset(path.replace("/", " ").split()),
        exact_session_ids=frozenset({unit_id}),
        descendant_session_ids=frozenset({unit_id}),
    )


def test_compact_index_supports_full_path_and_facet_competition() -> None:
    primary = _node("what:travel/paris", "what", "travel/paris", "note-1")
    weaker = _node("what:travel/london", "what", "travel/london", "note-2")
    other_facet = _node("where:travel/paris", "where", "travel/paris", "note-3")
    nodes = (primary, weaker, other_facet)
    embeddings: dict[str, np.ndarray] = {}
    values = {
        primary.node_id: np.asarray([1.0, 0.0], dtype=np.float32),
        weaker.node_id: np.asarray([0.8, 0.6], dtype=np.float32),
        other_facet.node_id: np.asarray([0.9, 0.436], dtype=np.float32),
    }
    for node in nodes:
        embeddings[readable_full_path(node)] = values[node.node_id]
        for level in readable_levels(node):
            embeddings[level] = values[node.node_id]

    index = CompactDenseTagIndex.build(nodes, embeddings, total_units=3)
    scores = index.scores(np.asarray([1.0, 0.0], dtype=np.float32), mode="full_path")

    assert index.candidates(scores, threshold=0.75) == frozenset(
        {"note-1", "note-2", "note-3"}
    )
    assert index.candidates(
        scores, threshold=0.75, facet_margin=0.15
    ) == frozenset({"note-1", "note-3"})
    assert index.candidates(
        scores,
        threshold=0.75,
        facet_margin=0.15,
        query="What did I visit?",
        inferred_facets_only=True,
    ) == frozenset({"note-1"})


def test_idf_body_scores_reward_rare_query_terms() -> None:
    features = (
        SessionFeatures("common", frozenset({"trip"}), frozenset(), 1),
        SessionFeatures("specific", frozenset({"trip", "kyoto"}), frozenset(), 1),
        SessionFeatures("other", frozenset({"trip", "osaka"}), frozenset(), 1),
    )

    scores = idf_body_scores("Which Kyoto trip?", features)

    assert scores["specific"] == 1.0
    assert 0 < scores["common"] < scores["specific"]
    assert scores["other"] == scores["common"]


def test_top_positive_ids_is_bounded_and_deterministic() -> None:
    scores = {"note-b": 0.5, "note-a": 0.5, "note-c": 0.0}

    assert top_positive_ids(scores, 1) == frozenset({"note-a"})
    assert top_positive_ids(scores, 3) == frozenset({"note-a", "note-b"})


def test_body_fringe_recovery_is_bounded_to_overlap_candidates() -> None:
    candidates = body_fringe_recovery_candidates(
        frozenset({"base"}),
        body_overlap=frozenset({"fringe-a", "fringe-b"}),
        dense_body_scores={
            "base": 0.1,
            "fringe-a": 0.8,
            "fringe-b": 0.7,
            "global": 0.9,
        },
        limit=1,
    )

    assert candidates == frozenset({"base", "fringe-a"})


def test_high_recall_filter_uses_facets_only_as_zero_evidence_fallback() -> None:
    node = _node("what:travel/paris", "what", "travel/paris", "dense")
    embeddings = {
        readable_full_path(node): np.asarray([1.0, 0.0], dtype=np.float32),
        **{
            level: np.asarray([1.0, 0.0], dtype=np.float32)
            for level in readable_levels(node)
        },
    }
    index = CompactDenseTagIndex.build((node,), embeddings, total_units=4)

    candidates = high_recall_filter_candidates(
        index=index,
        query_embedding=np.asarray([1.0, 0.0], dtype=np.float32),
        lexical_tag_candidates=frozenset({"lexical"}),
        body_overlap=frozenset({"body"}),
        facet_candidates=frozenset({"facet"}),
        dense_body_scores={"body": 0.5},
        body_fringe_limit=1,
    )

    assert candidates == frozenset({"dense", "lexical", "body"})


def test_conservative_recovery_adds_overlap_and_bounded_global_dense() -> None:
    candidates = conservative_recovery_candidates(
        frozenset({"base"}),
        body_overlap=frozenset({"body"}),
        dense_body_scores={"base": 0.1, "body": 0.2, "semantic": 0.9},
        global_dense_limit=1,
    )

    assert candidates == frozenset({"base", "body", "semantic"})
