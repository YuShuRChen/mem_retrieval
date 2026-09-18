import unittest
from datetime import date
from pathlib import Path
from dataclasses import FrozenInstanceError

from src.methods.tag_graph.graph import GraphEngine
from src.methods.tag_graph.models import Note, FiveWs, NA
from src.methods.tag_graph.retrieval.context import (
    build_retrieval_context,
    RetrievalContext,
    CorpusView,
)


class TestRetrievalContext(unittest.TestCase):
    def setUp(self):
        self.ontology_text = "- event\n- person\n"
        self.notes = [
            Note(
                path=Path("note1.md"),
                date=date(2026, 1, 10),
                turn=1,
                content="Caroline attended the event.",
                tags=[("who", "person"), ("what", "event")],
                five_ws=FiveWs(who=["person"], what=["event"], when=[NA], where=[NA], why=[NA]),
                extra_tags=[]
            )
        ]
        self.engine = GraphEngine()
        self.engine.build(self.notes, self.ontology_text)

    def test_context_immutability(self):
        context = self.engine.get_retrieval_context()
        self.assertIsInstance(context, RetrievalContext)
        self.assertIsInstance(context.all_notes, CorpusView)

        with self.assertRaises((FrozenInstanceError, TypeError, AttributeError)):
            context.all_notes = None

        with self.assertRaises((TypeError, AttributeError)):
            context.all_notes.lexical_idf["test"] = 1.0

    def test_context_reuse_across_searches(self):
        ctx1 = self.engine.get_retrieval_context()
        hits1 = self.engine.search("Caroline", k=1)
        ctx2 = self.engine.get_retrieval_context()
        hits2 = self.engine.search("Caroline", k=1)

        self.assertIs(ctx1, ctx2)
        self.assertEqual(len(hits1), len(hits2))

    def test_context_invalidation_on_rebuild(self):
        ctx_old = self.engine.get_retrieval_context()
        self.assertIsNotNone(ctx_old)

        new_notes = [
            Note(
                path=Path("note2.md"),
                date=date(2026, 1, 11),
                turn=1,
                content="Another meeting note.",
                tags=[("who", "person")],
                five_ws=FiveWs(who=["person"], what=[NA], when=[NA], where=[NA], why=[NA]),
                extra_tags=[]
            )
        ]
        self.engine.build(new_notes, self.ontology_text)
        ctx_new = self.engine.get_retrieval_context()

        self.assertIsNot(ctx_old, ctx_new)
        self.assertEqual(len(ctx_new.all_notes.files), 1)
        self.assertIn(Path("note2.md"), ctx_new.all_notes.files)


if __name__ == "__main__":
    unittest.main()
