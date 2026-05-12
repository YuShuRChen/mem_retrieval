import unittest
from graph import OntologyGraph, build_knowledge_graph
from models import Note
from retrieval import retrieve

class TestIntersectionSimilarity(unittest.TestCase):
    def test_overlap_similarity(self):
        og = OntologyGraph()
        og.parse_ontology("- #who/alice\n- #who/bob")
        
        notes = [
            # Topic 1: Alice + Project X + Office + Work
            Note(path="alice.md", content="...", 
                 tags=["#who/alice", "#what/project-x", "#where/office", "#why/work"]),
            # Topic 2: Alice & Bob + Project X + Office + Work
            Note(path="both.md", content="...", 
                 tags=["#who/alice", "#who/bob", "#what/project-x", "#where/office", "#why/work"])
        ]
        
        kg = build_knowledge_graph(notes, og)
        
        topics = [n for n, d in kg.nodes(data=True) if d.get("kind") == "topic"]
        self.assertEqual(len(topics), 2)
        
        # Check similarity edge
        # They should match on: what, where, why AND who (because Alice is in both)
        # Total matches: 4. Since 4 >= 3, they should be linked.
        edge_data = kg.get_edge_data(topics[0], topics[1]) or kg.get_edge_data(topics[1], topics[0])
        self.assertIsNotNone(edge_data)
        
        # Test the suggestion output
        hits = retrieve(kg, "tell me about alice", og)
        suggestion = hits[0].suggestion
        # Values canonicalize to title case; both topics share the implicit `Me`
        self.assertIn("Alice", suggestion)
        self.assertIn("who (", suggestion)
        print(f"Suggestion: {suggestion}")

if __name__ == "__main__":
    unittest.main()
