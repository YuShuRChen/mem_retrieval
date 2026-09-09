from pathlib import Path
from unittest.mock import MagicMock, patch

from src.evaluations.evaluation.retrievers.taggraph import TagGraphRetriever
from src.methods.tag_graph.models import RetrievalHit


@patch("src.methods.tag_graph.graph.TagGraph")
def test_tag_graph_adapter_refreshes_and_forwards_current_options(mock_tag_graph):
    engine = MagicMock()
    engine.engine.search.return_value = [
        RetrievalHit(
            path="/case/2024-01-01-001-note.md",
            score=0.75,
            metadata={"matched_tags": ["activity/running"]},
        )
    ]
    mock_tag_graph.return_value = engine
    options = {
        "use_tfidf": True,
        "mode": "full_specificity",
        "enable_recency": True,
    }

    retriever = TagGraphRetriever(case_dir=Path("/case"), method_options=options)
    results = retriever.search("running", depth=7)

    mock_tag_graph.assert_called_once_with(
        storage_dir=Path("/case"),
        llm=None,
        retrieval_strategy="localized",
    )
    engine._refresh_engine.assert_called_once_with()
    engine.engine.search.assert_called_once_with(
        "running",
        k=7,
        use_tfidf=True,
        strategy="localized",
        mode="full_specificity",
        enable_recency=True,
    )
    assert options == {
        "use_tfidf": True,
        "mode": "full_specificity",
        "enable_recency": True,
    }
    assert results[0].filename == "2024-01-01-001-note.md"
    assert results[0].score == 0.75
    assert results[0].path == Path("/case/2024-01-01-001-note.md")
    assert results[0].metadata == {"matched_tags": ["activity/running"]}


@patch("src.methods.tag_graph.graph.TagGraph")
def test_tag_graph_adapter_runs_adaptive_strategy_and_preserves_metadata(mock_graph):
    engine = MagicMock()
    engine.engine.search.return_value = [
        RetrievalHit(
            path="/case/2024-01-02-002-note.md",
            score=0.625,
            metadata={"topic_id": "topic:ignored-by-adapter"},
        )
    ]
    mock_graph.return_value = engine

    retriever = TagGraphRetriever(
        case_dir=Path("/case"),
        method_options={"strategy": "adaptive", "mode": "baseline"},
    )
    results = retriever.search("query", depth=4)

    mock_graph.assert_called_once_with(
        storage_dir=Path("/case"),
        llm=None,
        retrieval_strategy="adaptive",
    )
    engine._refresh_engine.assert_called_once_with()
    engine.engine.search.assert_called_once_with("query", k=4, strategy="adaptive")
    assert results[0].filename == "2024-01-02-002-note.md"
    assert results[0].score == 0.625
    assert results[0].path == Path("/case/2024-01-02-002-note.md")
    assert results[0].metadata == {}
