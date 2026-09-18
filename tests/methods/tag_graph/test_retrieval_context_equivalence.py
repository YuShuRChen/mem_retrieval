import unittest
from datetime import date
from pathlib import Path

from src.methods.tag_graph.graph import GraphEngine
from src.methods.tag_graph.models import Note, FiveWs, NA
from src.methods.tag_graph.retrieval import (
    retrieve,
    build_retrieval_context,
)

MODES = [
    "baseline",
    "no_recency",
    "no_siblings",
    "token_idf_match",
    "complete_tag_idf",
    "max_per_branch",
    "full_specificity",
]


class TestRetrievalContextEquivalence(unittest.TestCase):
    def setUp(self):
        self.ontology_text = (
            "- event\n"
            "    - lgbtq_support_group\n"
            "        - attended_lgbtq_support_group\n"
            "    - general_group\n"
            "- action\n"
            "    - need_support\n"
            "- person\n"
            "    - caroline #preference\n"
            "- me\n"
        )
        self.notes = [
            Note(
                path=Path("note_specific.md"),
                date=date(2026, 1, 10),
                turn=1,
                content="Caroline attended the LGBTQ support group meeting on Saturday.",
                tags=[("who", "person/caroline"), ("what", "event/lgbtq_support_group/attended_lgbtq_support_group")],
                five_ws=FiveWs(who=["person/caroline"], what=["event/lgbtq_support_group/attended_lgbtq_support_group"], when=[NA], where=[NA], why=[NA]),
                extra_tags=["preference/active"]
            ),
            Note(
                path=Path("note_generic1.md"),
                date=date(2026, 1, 11),
                turn=1,
                content="I need support with my daily routine.",
                tags=[("who", "me"), ("what", "action/need_support")],
                five_ws=FiveWs(who=["me"], what=["action/need_support"], when=[NA], where=[NA], why=[NA]),
                extra_tags=[]
            ),
            Note(
                path=Path("note_generic2.md"),
                date=date(2026, 1, 12),
                turn=1,
                content="Attended a general group discussion.",
                tags=[("who", "me"), ("what", "event/general_group")],
                five_ws=FiveWs(who=["me"], what=["event/general_group"], when=[NA], where=[NA], why=[NA]),
                extra_tags=[]
            ),
        ]
        self.engine = GraphEngine()
        self.engine.build(self.notes, self.ontology_text)
        self.context = build_retrieval_context(self.engine.kg, self.engine.ontology.graph)

    def test_equivalence_across_all_modes(self):
        query = "When did Caroline go to the LGBTQ support group?"

        for mode in MODES:
            for pref in (False, True, None):
                hits_no_ctx = retrieve(
                    query,
                    self.engine.kg,
                    self.engine.ontology.graph,
                    k=3,
                    mode=mode,
                    preference_only=pref,
                    debug_diagnostics=True,
                    context=None,
                )
                hits_with_ctx = retrieve(
                    query,
                    self.engine.kg,
                    self.engine.ontology.graph,
                    k=3,
                    mode=mode,
                    preference_only=pref,
                    debug_diagnostics=True,
                    context=self.context,
                )

                self.assertEqual(len(hits_no_ctx), len(hits_with_ctx), f"Mode {mode} (pref={pref}) hit count mismatch")
                for h1, h2 in zip(hits_no_ctx, hits_with_ctx):
                    self.assertEqual(h1.path, h2.path)
                    self.assertAlmostEqual(h1.score, h2.score, places=6)
                    self.assertEqual(h1.content, h2.content)
                    self.assertEqual(h1.metadata.get("matched_tags"), h2.metadata.get("matched_tags"))


if __name__ == "__main__":
    unittest.main()
