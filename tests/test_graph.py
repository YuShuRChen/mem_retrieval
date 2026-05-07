import unittest
from graph import OntologyGraph, build_knowledge_graph, extract_5ws_from_tags
from models import Note, FiveWs
from retrieval import retrieve


class TestGraph(unittest.TestCase):
    def test_multi_tag_5ws(self):
        tags = ["#who/alice", "#who/bob", "#what/project"]
        ws = extract_5ws_from_tags(tags)
        self.assertEqual(ws.who, ("alice", "bob"))
        self.assertEqual(ws.what, ("project",))
        self.assertEqual(ws.where, ("n/a",))

    def test_topic_similarity(self):
        og = OntologyGraph()
        # Define some ontology
        og.parse_ontology("- #who/alice\n- #who/bob\n- #what/meeting\n- #when/today\n- #where/office")

        notes = [
            # Topic A: Alice + Meeting + Today + Office
            Note(path="a.md", content="...", tags=["#who/alice", "#what/meeting", "#when/today", "#where/office"]),
            # Topic B: Alice + Bob + Meeting + Today + Office
            Note(path="b.md", content="...",
                 tags=["#who/alice", "#who/bob", "#what/meeting", "#when/today", "#where/office"])
        ]

        kg = build_knowledge_graph(notes, og)

        # Verify two distinct topics exist
        topics = [n for n, d in kg.nodes(data=True) if d.get("kind") == "topic"]
        self.assertEqual(len(topics), 2)

        # Verify similarity edge exists (sharing what, when, where)
        self.assertTrue(kg.has_edge(topics[0], topics[1]) or kg.has_edge(topics[1], topics[0]))

        # Test methods suggestion
        hits = retrieve(kg, "search for alice", og)
        self.assertTrue(any(h.suggestion and "Related topic found" in h.suggestion for h in hits))


if __name__ == "__main__":
    unittest.main()
