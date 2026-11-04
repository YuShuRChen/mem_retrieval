import pytest

from src.evaluations.evaluation.method_registry import (
    get_method_spec,
    methods_for_kind,
    validate_method_view,
)


def test_document_methods_share_raw_views():
    assert methods_for_kind("document_retriever") == ("bm25", "tfidf")
    assert validate_method_view("bm25", "raw-turn").name == "bm25"
    assert validate_method_view("tfidf", "raw_session").name == "tfidf"


def test_native_methods_are_separate_from_document_rankers():
    assert methods_for_kind("native_memory_system") == (
        "tag_graph",
        "tag_graph_tfidf",
        "adaptive_graph",
    )
    assert get_method_spec("tag-graph").kind == "native_memory_system"


def test_amem_is_reserved_until_official_adapter_tracks_provenance():
    assert get_method_spec("amem").implemented is False
    with pytest.raises(ValueError, match="not implemented"):
        validate_method_view("amem", "native")


def test_invalid_method_view_combination_is_rejected():
    with pytest.raises(ValueError, match="does not support"):
        validate_method_view("bm25", "native")
