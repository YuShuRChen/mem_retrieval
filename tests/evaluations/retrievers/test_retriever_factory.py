import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

from src.evaluations.evaluation.retriever_factory import create_retriever_factory


class TestRetrieverFactory(unittest.TestCase):
    @patch("src.evaluations.evaluation.retrievers.taggraph.TagGraphRetriever.__init__", return_value=None)
    def test_factory_tag_graph(self, mock_init):
        factory = create_retriever_factory(method="tag_graph")
        retriever = factory(case_dir=Path("/tmp"))
        mock_init.assert_called_once_with(case_dir=Path("/tmp"), method_options={"use_tfidf": False})

    @patch("src.evaluations.evaluation.retrievers.taggraph.TagGraphRetriever.__init__", return_value=None)
    def test_factory_adaptive_graph_selects_tag_graph_strategy(self, mock_init):
        factory = create_retriever_factory(method="adaptive_graph")
        retriever = factory(case_dir=Path("/tmp"))
        mock_init.assert_called_once_with(
            case_dir=Path("/tmp"),
            method_options={"strategy": "adaptive"},
        )

    def test_factory_adaptive_graph_rejects_unsupported_options(self):
        factory = create_retriever_factory(
            method="adaptive_graph",
            method_options={"restart_prob": 0.15},
        )

        with self.assertRaisesRegex(ValueError, "restart_prob"):
            factory(case_dir=Path("/tmp"))

    def test_factory_unknown_method(self):
        with self.assertRaises(ValueError):
            create_retriever_factory(method="invalid_graph")
