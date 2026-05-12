import unittest
from datetime import date, timedelta
from graph import OntologyGraph, build_knowledge_graph
from models import Note
from retrieval import retrieve

class TestTemporal(unittest.TestCase):
    def test_recency_bias(self):
        og = OntologyGraph()
        og.parse_ontology("- #who/alice")
        
        today = date.today()
        yesterday = today - timedelta(days=1)
        last_year = today - timedelta(days=365)
        
        notes = [
            # Note from last year
            Note(path="old.md", content="...", date=last_year, 
                 tags=["#who/alice", "#what/old"]),
            # Note from yesterday
            Note(path="new.md", content="...", date=yesterday, 
                 tags=["#who/alice", "#what/new"])
        ]
        kg = build_knowledge_graph(notes, og)
        
        # Query for Alice. 
        # Both match #who/alice (Base Score 1.0)
        # new.md should be #1 due to temporal multiplier
        hits = retrieve(kg, "tell me about alice", og)
        
        self.assertEqual(hits[0].path, "new.md")
        self.assertGreater(hits[0].score, hits[1].score)
        print(f"Scores: New={hits[0].score:.2f}, Old={hits[1].score:.2f}")

if __name__ == "__main__":
    unittest.main()
