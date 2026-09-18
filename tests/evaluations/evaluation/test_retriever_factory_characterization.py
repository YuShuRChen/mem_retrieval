from pathlib import Path
from unittest.mock import patch

import pytest

from src.evaluations.evaluation.retriever_factory import create_retriever_factory


@pytest.mark.parametrize(
    ("method", "caller_value", "forced_value"),
    [
        ("tag_graph", True, False),
        ("tag_graph_tfidf", False, True),
    ],
)
def test_tag_graph_factory_forces_alias_tfidf_and_preserves_other_options(
    method, caller_value, forced_value
):
    original = {"use_tfidf": caller_value, "mode": "no_recency"}

    with patch(
        "src.evaluations.evaluation.retriever_factory.TagGraphRetriever"
    ) as adapter:
        factory = create_retriever_factory(method=method, method_options=original)
        result = factory(case_dir=Path("/case"))

    assert result is adapter.return_value
    adapter.assert_called_once_with(
        case_dir=Path("/case"),
        method_options={"use_tfidf": forced_value, "mode": "no_recency"},
    )
    assert original == {"use_tfidf": caller_value, "mode": "no_recency"}


def test_adaptive_graph_factory_is_a_tag_graph_strategy_alias():
    original = {"mode": "baseline", "debug_diagnostics": False}

    with patch(
        "src.evaluations.evaluation.retriever_factory.TagGraphRetriever"
    ) as adapter:
        factory = create_retriever_factory(
            method=" ADAPTIVE_GRAPH ", method_options=original
        )
        result = factory(case_dir=Path("/case"))

    assert result is adapter.return_value
    adapter.assert_called_once_with(
        case_dir=Path("/case"),
        method_options={"strategy": "adaptive"},
    )
    assert original == {"mode": "baseline", "debug_diagnostics": False}


def test_adaptive_graph_factory_rejects_options_it_cannot_apply():
    factory = create_retriever_factory(
        method="adaptive_graph",
        method_options={"restart_prob": 0.15},
    )

    with pytest.raises(ValueError, match="restart_prob"):
        factory(case_dir=Path("/case"))


def test_unknown_retrieval_method_error_characterization():
    with pytest.raises(ValueError) as error:
        create_retriever_factory(method="unknown")

    assert str(error.value) == (
        "Unknown retrieval method: unknown. Supported: "
        "('tag_graph', 'tag_graph_tfidf', 'adaptive_graph')"
    )
