import unittest
from datetime import date
from pathlib import Path

from src.methods.tag_graph.graph import GraphEngine
from src.methods.tag_graph.models import Note, FiveWs, NA
from src.methods.tag_graph.retrieval.context import build_retrieval_context
from src.methods.tag_graph.retrieval.lexical import score_lexical_overlap


class TestLexical(unittest.TestCase):
    def setUp(self):
        self.ontology_text = "- event\n"
        self.notes = [
            Note(
                path=Path("note1.md"),
                date=date(2026, 1, 10),
                turn=1,
                content="Caroline attended the support group meeting.",
                tags=[("what", "event")],
                five_ws=FiveWs(who=[NA], what=["event"], when=[NA], where=[NA], why=[NA]),
                extra_tags=[]
            )
        ]
        self.engine = GraphEngine()
        self.engine.build(self.notes, self.ontology_text)
        self.context = build_retrieval_context(self.engine.kg, self.engine.ontology.graph)

    def test_score_lexical_overlap(self):
        qtokens = {"caroline", "support"}
        score = score_lexical_overlap(
            query_tokens=qtokens,
            file_node=Path("note1.md"),
            corpus=self.context.all_notes,
            use_tfidf=True
        )
        self.assertGreater(score, 0.0)

    def test_score_lexical_overlap_disabled(self):
        qtokens = {"caroline", "support"}
        score = score_lexical_overlap(
            query_tokens=qtokens,
            file_node=Path("note1.md"),
            corpus=self.context.all_notes,
            use_tfidf=False
        )
        self.assertEqual(score, 0.0)


if __name__ == "__main__":
    unittest.main()
