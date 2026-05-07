import unittest
from graph import OntologyGraph, build_knowledge_graph
from models import Note
from retrieval import retrieve

class TestAmbiguity(unittest.TestCase):
    def test_alias_conflict(self):
        og = OntologyGraph()
        # Alice could be Smith or Jones
        og.parse_ontology("- #who/alice-smith\n  - @alias #who/alice\n- #who/alice-jones\n  - @alias #who/alice")
        
        notes = [
            Note(path="vague.md", content="Meeting with Alice", 
                 tags=["#who/alice"])
        ]
        
        kg = build_knowledge_graph(notes, og)
        
        # Retrieval should flag the conflict
        hits = retrieve(kg, "Who is #who/alice?", og)
        
        self.assertEqual(len(hits), 1)
        self.assertIn("Ambiguity", hits[0].suggestion)
        # Tags canonicalize to title case
        self.assertIn("Alice-Smith", hits[0].suggestion)
        self.assertIn("Alice-Jones", hits[0].suggestion)
        print(f"Conflict Message: {hits[0].suggestion}")

if __name__ == "__main__":
    unittest.main()
