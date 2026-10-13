from pathlib import Path

import pytest

from src.methods.tag_graph.retrieval.method_ranking import (
    aggregate_file_scores,
    normalize_score_map,
    positive_candidates,
    rank_score_map,
    reciprocal_rank_fusion,
    weighted_score_fusion,
)


def test_file_scores_aggregate_to_session_by_strongest_note():
    scores = {"/notes/a.md": 0.2, "/notes/b.md": 0.8, "/notes/c.md": 0.4}
    units = {"s1": (Path("a.md"), Path("b.md")), "s2": (Path("c.md"),)}

    assert aggregate_file_scores(scores, units) == {"s1": 0.8, "s2": 0.4}


def test_weighted_and_reciprocal_rank_fusion_are_scale_independent():
    primary = {"a": 100.0, "b": 50.0, "c": 0.0}
    secondary = {"a": 0.0, "b": 0.5, "c": 1.0}

    assert normalize_score_map(primary) == {"a": 1.0, "b": 0.5, "c": 0.0}
    assert weighted_score_fusion(primary, secondary, secondary_weight=0.5) == {
        "a": 0.5,
        "b": 0.5,
        "c": 0.5,
    }
    fused = reciprocal_rank_fusion((primary, secondary), rank_constant=0)
    assert fused["a"] == pytest.approx(1 + 1 / 3)
    assert fused["c"] == pytest.approx(1 + 1 / 3)
    assert fused["b"] == pytest.approx(1.0)


def test_positive_candidates_and_stable_ranking():
    scores = {"b": 0.4, "a": 0.4, "c": 0.0}

    assert positive_candidates(scores) == frozenset({"a", "b"})
    assert rank_score_map(scores, {"a", "b", "c"}) == ("a", "b", "c")


def test_fusion_requires_matching_units():
    with pytest.raises(ValueError, match="same retrieval units"):
        weighted_score_fusion({"a": 1.0}, {"b": 1.0}, secondary_weight=0.5)
