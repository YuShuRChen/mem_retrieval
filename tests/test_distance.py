import unittest
from graph import OntologyGraph, build_knowledge_graph
from models import Note
from retrieval import retrieve

class TestDistanceScoring(unittest.TestCase):
    def test_decay(self):
        og = OntologyGraph()
        # ai (0) -> ml (1) -> nlp (2)
        og.parse_ontology("- #ai\n  - #ml\n    - #nlp")
        
        notes = [
            Note(path="ai.md", content="ai general", tags=["#ai", "#what/general"]),
            Note(path="nlp.md", content="nlp specific", tags=["#nlp", "#what/specific"])
        ]
        kg = build_knowledge_graph(notes, og)
        
        # Query for #nlp
        # nlp.md should be dist=0 (Score 1.0)
        # ai.md should be dist=2 (Score 1/3 = 0.33)
        hits = retrieve(kg, "tell me about #nlp", og)
        
        self.assertEqual(hits[0].path, "nlp.md")
        self.assertEqual(hits[1].path, "ai.md")
        self.assertAlmostEqual(hits[0].score, 1.0, places=1)
        self.assertAlmostEqual(hits[1].score, 0.33, places=1)
        print(f"Scores: Specific={hits[0].score}, Broad={hits[1].score}")

if __name__ == "__main__":
    unittest.main()
