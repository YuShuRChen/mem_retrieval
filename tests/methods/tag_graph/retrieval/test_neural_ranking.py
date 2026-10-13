from __future__ import annotations

import pytest

from src.methods.tag_graph.retrieval.neural_ranking import (
    document_text,
    fuse_scores,
    minmax_normalize,
)
from src.methods.tag_graph.retrieval.ranking_signals import RankingDocument


def test_minmax_normalize_handles_negative_scores() -> None:
    assert minmax_normalize({"a": -2.0, "b": 0.0, "c": 2.0}) == {
        "a": 0.0,
        "b": 0.5,
        "c": 1.0,
    }


def test_minmax_normalize_maps_ties_to_zero() -> None:
    assert minmax_normalize({"a": 4.0, "b": 4.0}) == {"a": 0.0, "b": 0.0}


def test_fuse_scores_uses_explicit_neural_weight() -> None:
    assert fuse_scores(
        {"a": 1.0, "b": 0.0},
        {"a": 0.0, "b": 1.0},
        neural_weight=0.25,
    ) == {"a": 0.75, "b": 0.25}


def test_fuse_scores_requires_same_units() -> None:
    with pytest.raises(ValueError, match="identical units"):
        fuse_scores({"a": 1.0}, {"b": 1.0}, neural_weight=0.5)


def test_document_text_exposes_embedding_fields_separately() -> None:
    document = RankingDocument(
        "n1", "The dog is named Pepper.",
        frozenset({"animal/dog", "name/pepper"}), frozenset(), None,
    )

    assert document_text(document, field="body") == "The dog is named Pepper."
    assert document_text(document, field="tags") == "animal/dog | name/pepper"
    assert document_text(document) == (
        "Tags: animal/dog | name/pepper\nNote: The dog is named Pepper."
    )
    with pytest.raises(ValueError, match="unknown embedding field"):
        document_text(document, field="session")
