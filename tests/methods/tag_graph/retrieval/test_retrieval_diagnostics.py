import unittest
from datetime import date
from pathlib import Path

from src.methods.tag_graph.graph import GraphEngine
from src.methods.tag_graph.models import Note, FiveWs, NA, RetrievalHit
from src.methods.tag_graph.retrieval.aggregation import score_tag_matches
from src.methods.tag_graph.retrieval.config import resolve_localized_config
from src.methods.tag_graph.retrieval.context import build_retrieval_context
from src.methods.tag_graph.retrieval.diagnostics import (
    add_gold_rank_diagnostics,
    build_file_diagnostics,
)
from src.methods.tag_graph.retrieval.query_matching import select_query_tags


class TestDiagnostics(unittest.TestCase):
    def setUp(self):
        self.ontology_text = "- event\n"
        self.notes = [
            Note(
                path=Path("note1.md"),
                date=date(2026, 1, 10),
                turn=1,
                content="Meeting note.",
                tags=[("what", "event")],
                five_ws=FiveWs(who=[NA], what=["event"], when=[NA], where=[NA], why=[NA]),
                extra_tags=[]
            )
        ]
        self.engine = GraphEngine()
        self.engine.build(self.notes, self.ontology_text)
        self.context = build_retrieval_context(self.engine.kg, self.engine.ontology.graph)

    def test_build_file_diagnostics(self):
        config = resolve_localized_config(debug_diagnostics=True)
        selection = select_query_tags(
            query="event",
            context=self.context,
            corpus=self.context.all_notes,
            config=config,
            preference_only=False
        )
        tag_scores = score_tag_matches(
            selected_query_tags=selection.selected,
            context=self.context,
            corpus=self.context.all_notes,
            config=config,
            preference_only=False
        )
        diag = build_file_diagnostics(
            file_node=Path("note1.md"),
            selection=selection,
            tag_scores=tag_scores,
            lexical_score=0.5,
            recency_multiplier=1.0,
            corpus=self.context.all_notes
        )
        self.assertIn("candidate_query_tags", diag)
        self.assertIn("selected_query_tags", diag)
        self.assertIn("token_idf_contributions", diag)
        self.assertIn("complete_tag_idf", diag)
        self.assertIn("direct_tag_contribution", diag)

    def test_add_gold_rank_diagnostics(self):
        hits = [
            RetrievalHit(path=Path("note1.md"), score=1.5, content="text", metadata={"diagnostics": {}}),
            RetrievalHit(path=Path("note2.md"), score=1.0, content="text", metadata={"diagnostics": {}})
        ]
        add_gold_rank_diagnostics(ranked_hits=hits, gold_evidence_paths=["note1.md"])
        self.assertEqual(hits[0].metadata["diagnostics"]["gold_ranks"], [1])
        self.assertIsNotNone(hits[0].metadata["diagnostics"]["gold_top_margin"])


if __name__ == "__main__":
    unittest.main()
