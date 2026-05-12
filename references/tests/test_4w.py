import unittest
from graph import OntologyGraph, build_knowledge_graph
from models import Note
from retrieval import retrieve

class Test4WClustering(unittest.TestCase):
    def test_different_dates_same_topic(self):
        og = OntologyGraph()
        og.parse_ontology("- #who/alice\n- #what/project")
        
        notes = [
            # Monday
            Note(path="mon.md", content="Started project", 
                 tags=["#who/alice", "#what/project", "#when/monday"]),
            # Tuesday
            Note(path="tue.md", content="Continued project", 
                 tags=["#who/alice", "#what/project", "#when/tuesday"])
        ]
        
        kg = build_knowledge_graph(notes, og)
        
        # Should only have ONE topic node
        topics = [n for n, d in kg.nodes(data=True) if d.get("kind") == "topic"]
        self.assertEqual(len(topics), 1)
        
        # Both files should be connected to it
        self.assertTrue(kg.has_edge(topics[0], "mon.md"))
        self.assertTrue(kg.has_edge(topics[0], "tue.md"))
        
        # Retrieval should get both
        hits = retrieve(kg, "What happened in the project?", og)
        paths = [h.path for h in hits]
        self.assertIn("mon.md", paths)
        self.assertIn("tue.md", paths)

if __name__ == "__main__":
    unittest.main()
