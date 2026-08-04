import unittest
from datetime import date
from pathlib import Path

from src.methods.tag_graph.graph import GraphEngine
from src.methods.tag_graph.models import Note, FiveWs, NA
from src.methods.tag_graph.retrieval.config import resolve_localized_config
from src.methods.tag_graph.retrieval.context import build_retrieval_context
from src.methods.tag_graph.retrieval.query_matching import (
    compute_query_tag_similarity,
    extract_tags_from_query,
    select_query_tags,
)


class TestQueryMatching(unittest.TestCase):
    def setUp(self):
        self.ontology_text = (
            "- event\n"
            "    - lgbtq_support_group\n"
            "        - attended_lgbtq_support_group\n"
            "- person\n"
            "    - caroline #preference\n"
            "- me\n"
        )
        self.notes = [
            Note(
                path=Path("note1.md"),
                date=date(2026, 1, 10),
                turn=1,
                content="Caroline attended lgbtq support group.",
                tags=[("who", "person/caroline"), ("what", "event/lgbtq_support_group/attended_lgbtq_support_group")],
                five_ws=FiveWs(who=["person/caroline"], what=["event/lgbtq_support_group/attended_lgbtq_support_group"], when=[NA], where=[NA], why=[NA]),
                extra_tags=["preference/active"]
            )
        ]
        self.engine = GraphEngine()
        self.engine.build(self.notes, self.ontology_text)
        self.context = build_retrieval_context(self.engine.kg, self.engine.ontology.graph)

    def test_compute_query_tag_similarity(self):
        idf_token = {"lgbtq": 3.0, "support": 1.0, "group": 1.0}
        qtokens = {"lgbtq", "support", "group", "meeting"}
        sim = compute_query_tag_similarity(
            query="attended lgbtq support group",
            tag="event/lgbtq_support_group",
            idf_token=idf_token,
            qtokens=qtokens
        )
        self.assertGreater(sim, 0.0)

    def test_generic_token_rejection(self):
        idf_token = {"group": 1.0}
        qtokens = {"group"}
        sim = compute_query_tag_similarity(
            query="group discussion",
            tag="event/group",
            idf_token=idf_token,
            qtokens=qtokens
        )
        self.assertEqual(sim, 0.0)

    def test_select_query_tags_token_idf(self):
        config = resolve_localized_config(mode="full_specificity")
        selection = select_query_tags(
            query="lgbtq support group",
            context=self.context,
            corpus=self.context.all_notes,
            config=config,
            preference_only=False
        )
        self.assertGreater(len(selection.selected), 0)

    def test_extract_tags_from_query(self):
        tags = extract_tags_from_query(
            query="Caroline attended",
            ontology=self.engine.ontology.graph,
            kg=self.engine.kg,
            preference_only=False
        )
        self.assertTrue(any("caroline" in t for t in tags))


if __name__ == "__main__":
    unittest.main()
