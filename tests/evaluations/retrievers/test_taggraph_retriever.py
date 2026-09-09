import unittest
from unittest.mock import MagicMock, patch
from pathlib import Path
from src.evaluations.evaluation.retrievers.taggraph import TagGraphRetriever


class TestTagGraphRetriever(unittest.TestCase):
    @patch("src.methods.tag_graph.graph.TagGraph")
    def test_search(self, mock_taggraph):
        mock_instance = MagicMock()
        mock_taggraph.return_value = mock_instance

        # Mock search hits
        mock_hit = MagicMock()
        mock_hit.path = "/tmp/case/2023-01-01-001-a.md"
        mock_hit.score = 0.95
        mock_instance.engine.search.return_value = [mock_hit]

        retriever = TagGraphRetriever(case_dir=Path("/tmp/case"))
        results = retriever.search("hello", depth=3)

        mock_taggraph.assert_called_once_with(
            storage_dir=Path("/tmp/case"),
            llm=None,
            retrieval_strategy="localized",
        )
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].filename, "2023-01-01-001-a.md")
        self.assertEqual(results[0].score, 0.95)
        mock_instance.engine.search.assert_called_once_with(
            "hello", k=3, use_tfidf=False, strategy="localized"
        )
        mock_instance._refresh_engine.assert_called_once()
