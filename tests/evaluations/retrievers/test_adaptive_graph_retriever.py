import unittest
from unittest.mock import MagicMock, patch
from pathlib import Path
from src.evaluations.evaluation.retrievers.adaptive_graph import AdaptiveGraphRetriever


class TestAdaptiveGraphRetriever(unittest.TestCase):
    @patch("src.methods.adaptive_graph.graph.AdaptiveGraph")
    def test_search(self, mock_adaptive_graph):
        mock_instance = MagicMock()
        mock_adaptive_graph.return_value = mock_instance

        # Mock search hits
        mock_hit = MagicMock()
        mock_hit.path = "/tmp/case/2023-01-01-002-b.md"
        mock_hit.score = 0.88
        mock_instance.engine.search.return_value = [mock_hit]

        retriever = AdaptiveGraphRetriever(case_dir=Path("/tmp/case"))
        results = retriever.search("world", depth=5)

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].filename, "2023-01-01-002-b.md")
        self.assertEqual(results[0].score, 0.88)
        mock_instance.engine.search.assert_called_once_with("world", k=5)
        mock_instance._refresh_engine.assert_called_once()
