import unittest
from graph import OntologyGraph, build_knowledge_graph
from models import Note
from retrieval import retrieve


class TestRanking(unittest.TestCase):
    def test_content_tie_breaker(self):
        og = OntologyGraph()
        og.parse_ontology("- #who/alice")

        notes = [
            # File 1: Alice + Coffee
            Note(path="coffee.md", content="Alice likes drinking coffee in the morning.",
                 tags=["#who/alice", "#what/n/a", "#when/n/a", "#where/n/a", "#why/n/a"]),
            # File 2: Alice + Server
            Note(path="server.md", content="Alice is fixing the database server today.",
                 tags=["#who/alice", "#what/n/a", "#when/n/a", "#where/n/a", "#why/n/a"])
        ]

        kg = build_knowledge_graph(notes, og)

        # Query for "Alice" and "Server"
        # Both match #who/alice (Tag Score: 1.0)
        # But server.md should win because of the content boost
        hits = retrieve(kg, "What is Alice doing with the server?", og)

        self.assertEqual(hits[0].path, "server.md")
        self.assertGreater(hits[0].score, hits[1].score)


if __name__ == "__main__":
    unittest.main()
