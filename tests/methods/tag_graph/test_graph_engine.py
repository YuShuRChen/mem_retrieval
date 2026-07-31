import unittest
import sys
from pathlib import Path
from datetime import date

# Ensure project root is in sys.path
_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.methods.tag_graph.graph import GraphEngine
from src.methods.tag_graph.models import Note, FiveWs, NA


class TestGraphEngine(unittest.TestCase):
    def test_graph_engine_build_and_search(self):
        engine = GraphEngine()
        # Entity-based ontology
        ontology_text = "- work\n    - coding\n- me\n- meeting"

        notes = [
            Note(
                path=Path("2026-05-12-note1.md"),
                date=date(2026, 5, 12),
                turn=1,
                content="I was coding a new feature today.",
                tags=[("who", "me"), ("what", "work/coding")],
                five_ws=FiveWs(who=["me"], what=["work/coding"], when=[NA], where=[NA], why=[NA]),
                extra_tags=[]
            ),
            Note(
                path=Path("2026-05-11-note2.md"),
                date=date(2026, 5, 11),
                turn=1,
                content="Met with the team for design.",
                tags=[("who", "me"), ("what", "meeting")],
                five_ws=FiveWs(who=["me"], what=["meeting"], when=[NA], where=[NA], why=[NA]),
                extra_tags=[]
            )
        ]

        engine.build(notes, ontology_text)

        # Verify entity nodes exist
        self.assertIn("work/coding", engine.kg.nodes)
        self.assertIn("me", engine.kg.nodes)

        # Search by tag or content
        hits = engine.search("coding notes", k=1)
        self.assertGreater(len(hits), 0)
        self.assertEqual(str(hits[0].path), "2026-05-12-note1.md")

    def test_topic_linking(self):
        engine = GraphEngine()
        notes = [
            Note(
                path=Path("note1.md"),
                date=date(2026, 5, 1),
                turn=1,
                content="Part 1",
                tags=[("who", "me"), ("what", "project_a")],
                five_ws=FiveWs(who=["me"], what=["project_a"], when=[NA], where=[NA], why=[NA]),
                extra_tags=[]
            ),
            Note(
                path=Path("note2.md"),
                date=date(2026, 5, 2),
                turn=2,
                content="Part 2",
                tags=[("who", "me"), ("what", "project_a")],
                five_ws=FiveWs(who=["me"], what=["project_a"], when=[NA], where=[NA], why=[NA]),
                extra_tags=[]
            )
        ]
        engine.build(notes, "- project_a\n- me")

        # Should be same topic node
        topics = [n for n, d in engine.kg.nodes(data=True) if d.get("kind") == "topic"]
        self.assertEqual(len(topics), 1)

        successors = list(engine.kg.successors(topics[0]))
        self.assertIn(Path("note1.md"), successors)
        self.assertIn(Path("note2.md"), successors)

    def test_similarity_edges(self):
        engine = GraphEngine()
        # Topic 1: me, project_a, home, monday, work
        # Topic 2: me, project_b, home, tuesday, work
        # Matches: who(me), where(home), why(work) -> 3 matches (Threshold)
        notes = [
            Note(
                path=Path("n1.md"), date=date(2026, 5, 1), turn=1, content="C1",
                tags=[("who", "me"), ("what", "project_a"), ("where", "home"), ("when", "monday"), ("why", "work")],
                five_ws=FiveWs(who=["me"], what=["project_a"], where=["home"], when=["monday"], why=["work"]),
                extra_tags=[]
            ),
            Note(
                path=Path("n2.md"), date=date(2026, 5, 2), turn=1, content="C2",
                tags=[("who", "me"), ("what", "project_b"), ("where", "home"), ("when", "tuesday"), ("why", "work")],
                five_ws=FiveWs(who=["me"], what=["project_b"], where=["home"], when=["tuesday"], why=["work"]),
                extra_tags=[]
            )
        ]
        engine.build(notes, "- project_a\n- project_b\n- me\n- home\n- monday\n- tuesday\n- work")
        
        topics = [n for n, d in engine.kg.nodes(data=True) if d.get("kind") == "topic"]
        self.assertEqual(len(topics), 2)
        
        # Check for similarity edge
        has_sim = any(d.get("kind") == "similarity" for u, v, d in engine.kg.edges(data=True))
        self.assertTrue(has_sim)

    def test_search_weighting(self):
        engine = GraphEngine()
        today = date.today()
        from datetime import timedelta
        
        # Note 1: Recent
        # Note 2: Old (30 days)
        notes = [
            Note(
                path=Path("recent.md"), date=today, turn=1, content="The gold is here.",
                tags=[("who", "me"), ("what", "treasure")],
                five_ws=FiveWs(who=["me"], what=["treasure"], when=[NA], where=[NA], why=[NA]),
                extra_tags=[]
            ),
            Note(
                path=Path("old.md"), date=today - timedelta(days=30), turn=1, content="The gold was there.",
                tags=[("who", "me"), ("what", "treasure")],
                five_ws=FiveWs(who=["me"], what=["treasure"], when=[NA], where=[NA], why=[NA]),
                extra_tags=[]
            )
        ]
        engine.build(notes, "- treasure\n- me")
        
        hits = engine.search("gold treasure", k=2)
        self.assertEqual(len(hits), 2)
        # Recent should be first
        self.assertEqual(str(hits[0].path), "recent.md")

    def test_normal_search_does_not_double_score_preference_branch(self):
        engine = GraphEngine()
        today = date.today()
        notes = [
            Note(
                path=Path("preference.md"),
                date=today,
                turn=1,
                content="I like running.",
                tags=[
                    ("what", "activity/running"),
                    ("extra", "preference/activity/running"),
                ],
                five_ws=FiveWs(
                    who=[NA],
                    what=["activity/running"],
                    when=[NA],
                    where=[NA],
                    why=[NA],
                ),
                extra_tags=["preference/activity/running"],
            ),
            Note(
                path=Path("fact.md"),
                date=today,
                turn=1,
                content="Running was discussed.",
                tags=[("what", "activity/running")],
                five_ws=FiveWs(
                    who=[NA],
                    what=["activity/running"],
                    when=[NA],
                    where=[NA],
                    why=[NA],
                ),
                extra_tags=[],
            ),
        ]
        engine.build(
            notes,
            (
                "- activity\n"
                "    - running\n"
                "- preference\n"
                "    - activity\n"
                "        - running"
            ),
        )

        hits = engine.search("running", k=2, use_tfidf=False)

        self.assertEqual(len(hits), 2)
        self.assertAlmostEqual(hits[0].score, hits[1].score)
        for hit in hits:
            self.assertFalse(
                any(
                    tag.startswith("preference/")
                    for tag in hit.metadata["matched_tags"]
                )
            )

    def test_preference_search_filters_files_before_scoring(self):
        engine = GraphEngine()
        today = date.today()
        shared_five_ws = FiveWs(
            who=[NA],
            what=["activity/running"],
            when=[NA],
            where=[NA],
            why=[NA],
        )
        notes = [
            Note(
                path=Path("preference.md"),
                date=today,
                turn=1,
                content="I like running.",
                tags=[
                    ("what", "activity/running"),
                    ("extra", "preference/activity/running"),
                ],
                five_ws=shared_five_ws,
                extra_tags=["preference/activity/running"],
            ),
            Note(
                path=Path("fact.md"),
                date=today,
                turn=1,
                content="This also says running and preference repeatedly.",
                tags=[("what", "activity/running")],
                five_ws=shared_five_ws,
                extra_tags=[],
            ),
        ]
        engine.build(
            notes,
            (
                "- activity\n"
                "    - running\n"
                "- preference\n"
                "    - activity\n"
                "        - running"
            ),
        )

        hits = engine.search("running", k=5, preference_only=True)

        self.assertEqual(
            [str(hit.path) for hit in hits],
            ["preference.md"],
        )

    def test_preference_root_search_supports_deep_and_legacy_paths(self):
        engine = GraphEngine()
        today = date.today()
        notes = [
            Note(
                path=Path("deep.md"),
                date=today,
                turn=1,
                content="I prefer pandas.",
                tags=[
                    ("what", "software/library/python/pandas"),
                    (
                        "extra",
                        "preference/software/library/python/pandas",
                    ),
                ],
                five_ws=FiveWs(
                    who=[NA],
                    what=["software/library/python/pandas"],
                    when=[NA],
                    where=[NA],
                    why=[NA],
                ),
                extra_tags=[
                    "preference/software/library/python/pandas"
                ],
            ),
            Note(
                path=Path("legacy.md"),
                date=today,
                turn=1,
                content="I love tea.",
                tags=[("extra", "preference/loves_tea")],
                five_ws=FiveWs(
                    who=[NA],
                    what=[NA],
                    when=[NA],
                    where=[NA],
                    why=[NA],
                ),
                extra_tags=["preference/loves_tea"],
            ),
        ]
        engine.build(
            notes,
            (
                "- preference\n"
                "    - loves_tea\n"
                "    - software\n"
                "        - library\n"
                "            - python\n"
                "                - pandas\n"
                "- software\n"
                "    - library\n"
                "        - python\n"
                "            - pandas"
            ),
        )

        hits = engine.search("#preference", k=5)

        self.assertEqual(
            {str(hit.path) for hit in hits},
            {"deep.md", "legacy.md"},
        )


if __name__ == "__main__":
    unittest.main()
