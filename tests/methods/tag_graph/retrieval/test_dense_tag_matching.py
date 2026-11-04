import numpy as np

from src.methods.tag_graph.retrieval.dense_tag_matching import (
    DenseTagIndex,
    readable_full_path,
    readable_levels,
    required_tag_texts,
)
from src.methods.tag_graph.retrieval.tag_candidates import TagNode, candidate_sessions


def _node(node_id: str, path: str, unit: str) -> TagNode:
    return TagNode(
        node_id=node_id,
        facet="who",
        path=path,
        depth=len(path.split("/")),
        tokens=frozenset(),
        exact_session_ids=frozenset({unit}),
        descendant_session_ids=frozenset({unit}),
    )


def test_dense_tag_index_scores_full_paths_and_levels_independently() -> None:
    partner = _node("who:person/partner", "person/partner", "s1")
    coworker = _node("who:person/coworker", "person/coworker", "s2")
    nodes = (partner, coworker)
    texts = required_tag_texts(nodes)
    assert readable_full_path(partner) == "who: person > partner"
    assert readable_levels(partner) == ("who: person", "who: partner")
    vectors = {
        text: np.asarray(value, dtype=np.float32)
        for text, value in {
            "who: person > partner": (1.0, 0.0),
            "who: person > coworker": (0.0, 1.0),
            "who: person": (0.2, 0.2),
            "who: partner": (0.9, 0.0),
            "who: coworker": (0.0, 0.8),
        }.items()
        if text in texts
    }
    index = DenseTagIndex.build(nodes, vectors)
    query = np.asarray((1.0, 0.0), dtype=np.float32)

    full = index.ranked(query, representation="full_path", threshold=0.85)
    levels = index.ranked(query, representation="level_max", threshold=0.85)

    assert candidate_sessions(full) == frozenset({"s1"})
    assert candidate_sessions(levels) == frozenset({"s1"})
    assert full[0].node.node_id == "who:person/partner"
