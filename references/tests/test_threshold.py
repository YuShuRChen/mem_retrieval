import unittest
from graph import OntologyGraph, build_knowledge_graph
from models import Note
from retrieval import retrieve

class TestThreshold(unittest.TestCase):
    def test_relevance_floor(self):
        og = OntologyGraph()
        # Ontology only knows about Alice
        og.parse_ontology("- #who/alice")
        
        notes = [
            Note(path="alice.md", content="Alice is a software engineer.", 
                 tags=["#who/alice", "#who/me"])
        ]
        kg = build_knowledge_graph(notes, og)
        
        # Test 1: Irrelevant query
        # "weather" is not in ontology, "me" is in query but weighted low (0.1)
        # Total score will be around 0.1 + tiny content boost. < 1.0
        hits = retrieve(kg, "What is the weather today, tell me?", og)
        self.assertEqual(len(hits), 0, "Should return nothing for irrelevant query")
        
        # Test 2: Relevant query
        # "alice" is a direct match (1.0)
        hits = retrieve(kg, "Tell me about Alice", og)
        self.assertGreater(len(hits), 0, "Should return results for relevant query")
        self.assertEqual(hits[0].path, "alice.md")

if __name__ == "__main__":
    unittest.main()
