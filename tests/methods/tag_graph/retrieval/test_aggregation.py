import unittest
from datetime import date
from pathlib import Path

from src.methods.tag_graph.graph import GraphEngine
from src.methods.tag_graph.models import Note, FiveWs, NA
from src.methods.tag_graph.retrieval.aggregation import score_tag_matches
from src.methods.tag_graph.retrieval.config import resolve_localized_config
from src.methods.tag_graph.retrieval.context import build_retrieval_context
from src.methods.tag_graph.retrieval.contracts import SelectedQueryTag


class TestAggregation(unittest.TestCase):
    def setUp(self):
        self.ontology_text = (
            "- event\n"
            "    - lgbtq_support_group\n"
            "        - attended_lgbtq_support_group\n"
        )
        self.notes = [
            Note(
                path=Path("note1.md"),
                date=date(2026, 1, 10),
                turn=1,
                content="Attended lgbtq support group.",
                tags=[("what", "event/lgbtq_support_group/attended_lgbtq_support_group")],
                five_ws=FiveWs(who=[NA], what=["event/lgbtq_support_group/attended_lgbtq_support_group"], when=[NA], where=[NA], why=[NA]),
                extra_tags=[]
            )
        ]
        self.engine = GraphEngine()
        self.engine.build(self.notes, self.ontology_text)
        self.context = build_retrieval_context(self.engine.kg, self.engine.ontology.graph)

    def test_score_tag_matches_additive(self):
        sqt = SelectedQueryTag(
            tag="event/lgbtq_support_group/attended_lgbtq_support_group",
            weight=1.0,
            match_score=1.0,
            matched_tokens=("attended", "lgbtq", "support", "group"),
            token_idf_contributions={},
            branch="event"
        )
        config = resolve_localized_config(mode="baseline")
        res = score_tag_matches(
            selected_query_tags=(sqt,),
            context=self.context,
            corpus=self.context.all_notes,
            config=config,
            preference_only=False
        )
        self.assertIn(Path("note1.md"), res.tag_scores_by_file)
        self.assertGreater(res.tag_scores_by_file[Path("note1.md")], 0.0)

    def test_score_tag_matches_max_per_branch(self):
        sqt = SelectedQueryTag(
            tag="event/lgbtq_support_group/attended_lgbtq_support_group",
            weight=1.0,
            match_score=1.0,
            matched_tokens=("attended", "lgbtq", "support", "group"),
            token_idf_contributions={},
            branch="event"
        )
        config = resolve_localized_config(mode="max_per_branch")
        res = score_tag_matches(
            selected_query_tags=(sqt,),
            context=self.context,
            corpus=self.context.all_notes,
            config=config,
            preference_only=False
        )
        self.assertIn(Path("note1.md"), res.tag_scores_by_file)


if __name__ == "__main__":
    unittest.main()
