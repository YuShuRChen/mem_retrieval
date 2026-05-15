import unittest
from datetime import date
from src.methods.tag_graph.graph import GraphEngine
from src.methods.tag_graph.models import Note


class TestGraphEngine(unittest.TestCase):
    def test_graph_engine_build_and_search(self):
        engine = GraphEngine()
        # Entity-based ontology
        ontology_text = "- Work\n  - Coding"

        notes = [
            Note(
                path="2026-05-12-note1.md",
                date=date(2026, 5, 12),
                content="I was coding a new feature today.",
                tags=[("who", "Me"), ("what", "Work/Coding")]
            ),
            Note(
                path="2026-05-11-note2.md",
                date=date(2026, 5, 11),
                content="Met with the team for design.",
                tags=[("who", "Me"), ("what", "Meeting")]
            )
        ]

        engine.build(notes, ontology_text)

        # Verify entity nodes exist (Full paths, no hashes)
        self.assertIn("Work/Coding", engine.kg.nodes)
        self.assertIn("Me", engine.kg.nodes)

        # Search by tag or content
        hits = engine.search("coding notes", k=1)
        self.assertGreater(len(hits), 0)
        self.assertEqual(hits[0].path, "2026-05-12-note1.md")

    def test_topic_linking(self):
        engine = GraphEngine()
        notes = [
            Note(
                path="note1.md",
                date=date(2026, 5, 1),
                content="Part 1",
                tags=[("who", "Me"), ("what", "Project_A")]
            ),
            Note(
                path="note2.md",
                date=date(2026, 5, 2),
                content="Part 2",
                tags=[("who", "Me"), ("what", "Project_A")]
            )
        ]
        engine.build(notes, "- Project_A")

        # Should be same topic node
        topics = [n for n, d in engine.kg.nodes(data=True) if d.get("kind") == "topic"]
        self.assertEqual(len(topics), 1)

        successors = list(engine.kg.successors(topics[0]))
        self.assertIn("note1.md", successors)
        self.assertIn("note2.md", successors)


if __name__ == "__main__":
    unittest.main()
