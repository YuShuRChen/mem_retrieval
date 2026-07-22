import unittest
from unittest.mock import MagicMock, patch
from pathlib import Path
from src.evaluations.retrievers.openclaw import OpenClawRetriever


class TestOpenClawRetriever(unittest.TestCase):
    @patch("src.methods.openclaw.graph.OpenClaw")
    def test_search_raises_not_implemented(self, mock_openclaw):
        mock_instance = MagicMock()
        mock_openclaw.return_value = mock_instance
        # OpenClaw stub raises NotImplementedError on query
        mock_instance.query.side_effect = NotImplementedError("stub")

        retriever = OpenClawRetriever(case_dir=Path("/tmp"))
        with self.assertRaises(NotImplementedError):
            retriever.search("test", depth=10)
        
        mock_instance.query.assert_called_once_with("test")
