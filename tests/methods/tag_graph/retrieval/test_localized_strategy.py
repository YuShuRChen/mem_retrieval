import unittest
from datetime import date
from pathlib import Path

from src.methods.tag_graph.graph import GraphEngine
from src.methods.tag_graph.models import Note, FiveWs, NA
from src.methods.tag_graph.retrieval.config import resolve_localized_config
from src.methods.tag_graph.retrieval.context import build_retrieval_context
from src.methods.tag_graph.retrieval.legacy import retrieve
from src.methods.tag_graph.retrieval.strategies.localized import (
    LocalizedRetrievalStrategy,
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


class TestLocalizedStrategy(unittest.TestCase):
    def setUp(self):
        self.ontology_text = (
            "- event\n"
            "    - lgbtq_support_group\n"
            "        - attended_lgbtq_support_group\n"
            "    - general_group\n"
            "- person\n"
            "    - caroline #preference\n"
            "- me\n"
        )
        self.notes = [
            Note(
                path=Path("note1.md"),
                date=date(2026, 1, 10),
                turn=1,
                content="Caroline attended LGBTQ support group.",
                tags=[("who", "person/caroline"), ("what", "event/lgbtq_support_group/attended_lgbtq_support_group")],
                five_ws=FiveWs(who=["person/caroline"], what=["event/lgbtq_support_group/attended_lgbtq_support_group"], when=[NA], where=[NA], why=[NA]),
                extra_tags=["preference/active"]
            ),
            Note(
                path=Path("note2.md"),
                date=date(2026, 1, 11),
                turn=1,
                content="General discussion note.",
                tags=[("who", "me"), ("what", "event/general_group")],
                five_ws=FiveWs(who=["me"], what=["event/general_group"], when=[NA], where=[NA], why=[NA]),
                extra_tags=[]
            )
        ]
        self.engine = GraphEngine()
        self.engine.build(self.notes, self.ontology_text)
        self.context = build_retrieval_context(self.engine.kg, self.engine.ontology.graph)

    def test_equivalence_with_legacy_retrieve(self):
        query = "Caroline attended support group"
        strategy = LocalizedRetrievalStrategy()

        for mode in MODES:
            config = resolve_localized_config(mode=mode, debug_diagnostics=True)
            hits_strat = strategy.retrieve(
                query=query,
                context=self.context,
                config=config,
                limit=3,
                preference_only=False,
                gold_evidence_paths=["note1.md"]
            )
            hits_legacy = retrieve(
                query=query,
                kg=self.engine.kg,
                ontology=self.engine.ontology.graph,
                k=3,
                mode=mode,
                debug_diagnostics=True,
                gold_evidence_paths=["note1.md"],
                context=self.context
            )

            self.assertEqual(len(hits_strat), len(hits_legacy))
            for h1, h2 in zip(hits_strat, hits_legacy):
                self.assertEqual(h1.path, h2.path)
                self.assertAlmostEqual(h1.score, h2.score, places=6)
                self.assertEqual(h1.content, h2.content)


if __name__ == "__main__":
    unittest.main()
