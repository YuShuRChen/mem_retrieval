import unittest
from graph import OntologyGraph, build_knowledge_graph
from models import Note
from retrieval import retrieve

class TestExtraTags(unittest.TestCase):
    def test_auxiliary_metadata(self):
        og = OntologyGraph()
        og.parse_ontology("- #who/alice\n- #urgent")
        
        notes = [
            Note(path="note.md", content="Content", 
                 tags=["#who/alice", "#urgent", "#custom-flag"])
        ]
        
        kg = build_knowledge_graph(notes, og)
        
        # 1. Search by core tag
        hits = retrieve(kg, "search for alice", og)
        self.assertEqual(len(hits), 1)
        self.assertIn("#urgent", hits[0].extra_tags)
        self.assertIn("#custom-flag", hits[0].extra_tags)
        
        # 2. Search by auxiliary tag (#urgent)
        hits2 = retrieve(kg, "what is #urgent?", og)
        self.assertEqual(len(hits2), 1)
        self.assertEqual(hits2[0].path, "note.md")

if __name__ == "__main__":
    unittest.main()
