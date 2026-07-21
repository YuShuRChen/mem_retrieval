import unittest
import sys
import tempfile
import shutil
import json
from pathlib import Path
from datetime import date

# Ensure project root is in sys.path
_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.methods.adaptive_graph.graph import AdaptiveGraph


class TestAdaptiveGraph(unittest.TestCase):
    def setUp(self):
        self.temp_storage = Path(tempfile.mkdtemp())
        self.graph = AdaptiveGraph(storage_dir=self.temp_storage)

    def tearDown(self):
        shutil.rmtree(self.temp_storage)

    def test_remember_and_pagerank_retrieval(self):
        # Ingest two sessions with different dates
        res1 = json.dumps({
            "who": ["me"],
            "what": ["concert/ticket_purchase"],
            "when": ["today"],
            "where": ["home"],
            "why": ["to see phoebe bridgers"],
            "summary": "Bought a concert ticket to see Phoebe Bridgers."
        })
        self.graph.remember({
            "prompt": "What did you buy?",
            "response": res1,
            "file_date": date(2023, 5, 20)
        })

        res2 = json.dumps({
            "who": ["me"],
            "what": ["travel/flight_checkin"],
            "when": ["tomorrow"],
            "where": ["airport"],
            "why": ["to fly to the concert"],
            "summary": "Checked in for flight to Los Angeles."
        })
        self.graph.remember({
            "prompt": "Are you ready to travel?",
            "response": res2,
            "file_date": date(2023, 5, 21)
        })

        # Run query
        self.graph._refresh_engine()
        hits = self.graph.engine.search("Phoebe Bridgers ticket", k=3)

        # Verify hits structure and ranking
        self.assertTrue(len(hits) > 0)
        
        # Check that score is computed and matches expected fields
        for hit in hits:
            self.assertTrue(isinstance(hit.score, float))
            self.assertTrue(hit.score >= 0.0)
            self.assertTrue("topic_id" in hit.metadata)
            self.assertTrue("comment" in hit.metadata)
            self.assertIn("PageRank", hit.metadata["comment"])

        # S1 should rank highest since it matches tags/keywords
        self.assertIn("Bought a concert ticket", hits[0].content)


if __name__ == "__main__":
    unittest.main()
