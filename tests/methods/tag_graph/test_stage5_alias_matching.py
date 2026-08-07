"""Unit tests for Stage 5 alias-aware query matching."""

import unittest
from datetime import date
from pathlib import Path

from src.methods.tag_graph.graph import GraphEngine, TagGraph
from src.methods.tag_graph.models import FiveWs, NA, Note
from src.methods.tag_graph.retrieval.config import LocalizedRetrievalConfig
from src.methods.tag_graph.retrieval.query_matching import select_query_tags


class TestStage5AliasMatching(unittest.TestCase):
    def setUp(self):
        self.ontology_text = (
            "- organization\n"
            "    - autocare_plus\n"
            "        - @alias AutoCare Plus\n"
            "        - @alias Auto Care Plus\n"
            "        - @alias AutoCare+\n"
            "- company\n"
            "    - apple\n"
            "        - @alias Apple\n"
            "- fruit\n"
            "    - apple\n"
            "        - @alias Apple\n"
            "- store\n"
            "    - store_10842\n"
            "        - @alias AutoCare Plus Repair Shop\n"
        )
        self.notes = [
            Note(
                path=Path("note_autocare.md"),
                date=date(2026, 1, 10),
                turn=1,
                content="AutoCare Plus charged $150 for brake fluid service.",
                tags=[("who", "organization/autocare_plus")],
                five_ws=FiveWs(who=["organization/autocare_plus"], what=[NA], when=[NA], where=[NA], why=[NA]),
                extra_tags=[],
            ),
            Note(
                path=Path("note_apple_corp.md"),
                date=date(2026, 1, 11),
                turn=2,
                content="Apple stock price rose after earnings quarterly report.",
                tags=[("who", "company/apple")],
                five_ws=FiveWs(who=["company/apple"], what=[NA], when=[NA], where=[NA], why=[NA]),
                extra_tags=[],
            ),
            Note(
                path=Path("note_apple_fruit.md"),
                date=date(2026, 1, 12),
                turn=3,
                content="Baked a fresh apple pie with cinnamon.",
                tags=[("what", "fruit/apple")],
                five_ws=FiveWs(who=[NA], what=["fruit/apple"], when=[NA], where=[NA], why=[NA]),
                extra_tags=[],
            ),
            Note(
                path=Path("note_store.md"),
                date=date(2026, 1, 13),
                turn=4,
                content="Receipt from AutoCare Plus Repair Shop for oil change.",
                tags=[("where", "store/store_10842")],
                five_ws=FiveWs(who=[NA], what=[NA], when=[NA], where=["store/store_10842"], why=[NA]),
                extra_tags=[],
            ),
        ]
        self.engine = GraphEngine()
        self.engine.build(self.notes, self.ontology_text)

    def test_1_exact_alias_query(self):
        ctx = self.engine.get_retrieval_context()
        res = select_query_tags(
            query="What did AutoCare Plus charge me?",
            context=ctx,
            corpus=ctx.all_notes,
            config=LocalizedRetrievalConfig(),
            preference_only=False,
        )
        selected_tags = [x.tag for x in res.selected]
        self.assertIn("organization/autocare_plus", selected_tags)

    def test_2_canonical_query_unchanged(self):
        ctx = self.engine.get_retrieval_context()
        res = select_query_tags(
            query="autocare plus",
            context=ctx,
            corpus=ctx.all_notes,
            config=LocalizedRetrievalConfig(),
            preference_only=False,
        )
        selected_tags = [x.tag for x in res.selected]
        self.assertIn("organization/autocare_plus", selected_tags)

    def test_3_no_score_multiplication(self):
        ctx = self.engine.get_retrieval_context()
        res = select_query_tags(
            query="AutoCare Plus Auto Care Plus AutoCare+",
            context=ctx,
            corpus=ctx.all_notes,
            config=LocalizedRetrievalConfig(),
            preference_only=False,
        )
        autocare_selected = [x for x in res.selected if x.tag == "organization/autocare_plus"]
        self.assertEqual(len(autocare_selected), 1)
        # Score is bounded by max similarity (<= 1.5), not multiplied by 3
        self.assertLessEqual(autocare_selected[0].match_score, 1.5)

    def test_4_ambiguous_alias(self):
        ctx = self.engine.get_retrieval_context()
        res = select_query_tags(
            query="Apple",
            context=ctx,
            corpus=ctx.all_notes,
            config=LocalizedRetrievalConfig(),
            preference_only=False,
        )
        selected_tags = {x.tag for x in res.selected}
        self.assertIn("company/apple", selected_tags)
        self.assertIn("fruit/apple", selected_tags)

    def test_5_context_disambiguation(self):
        hits_corp = self.engine.search("Apple stock price earnings", k=3)
        hits_fruit = self.engine.search("apple pie recipe cinnamon", k=3)

        self.assertEqual(Path(hits_corp[0].path).name, "note_apple_corp.md")
        self.assertEqual(Path(hits_fruit[0].path).name, "note_apple_fruit.md")

    def test_6_alias_does_not_enter_tag_pool(self):
        ctx = self.engine.get_retrieval_context()
        for tag in ctx.tag_pool:
            self.assertTrue(self.engine.ontology.is_canonical(str(tag)))
            self.assertFalse(str(tag).startswith("alias:"))

    def test_7_statistics_unchanged_by_alias_matching(self):
        ctx1 = self.engine.get_retrieval_context()
        df1 = ctx1.all_notes.complete_tag_document_frequency
        token_df1 = ctx1.all_notes.tag_token_document_frequency
        idf1 = ctx1.all_notes.tag_idf

        self.engine.ontology.add_alias("organization/autocare_plus", "Extra AutoCare Alias")
        self.engine.retrieval_context = None

        ctx2 = self.engine.get_retrieval_context()
        self.assertEqual(df1, ctx2.all_notes.complete_tag_document_frequency)
        self.assertEqual(token_df1, ctx2.all_notes.tag_token_document_frequency)
        self.assertEqual(idf1, ctx2.all_notes.tag_idf)

    def test_8_retrieval_improvement_fixture(self):
        hits = self.engine.search("AutoCare Plus Repair Shop", k=3)
        # Gold note attached to non-descript leaf store_10842 is retrieved via alias AutoCare Plus Repair Shop
        self.assertEqual(Path(hits[0].path).name, "note_store.md")

    def test_9_diagnostics_expose_match_source_and_matched_text(self):
        ctx = self.engine.get_retrieval_context()
        res = select_query_tags(
            query="AutoCare Plus Repair Shop",
            context=ctx,
            corpus=ctx.all_notes,
            config=LocalizedRetrievalConfig(),
            preference_only=False,
        )
        match_info = {x.tag: (x.match_source, x.matched_text) for x in res.selected}
        self.assertIn("store/store_10842", match_info)
        src, txt = match_info["store/store_10842"]
        self.assertEqual(src, "alias")
        self.assertEqual(txt, "AutoCare Plus Repair Shop")

    def test_stage_5_completion_criterion(self):
        engine = GraphEngine()
        engine.ontology.add_tag("organization/autocare_plus")
        engine.ontology.add_alias(
            "organization/autocare_plus",
            "AutoCare Plus",
        )

        ctx = engine.get_retrieval_context()

        selected = select_query_tags(
            query="What did AutoCare Plus charge me?",
            context=ctx,
            corpus=ctx.all_notes,
            config=LocalizedRetrievalConfig(),
            preference_only=False,
        ).selected

        self.assertTrue(any(x.tag == "organization/autocare_plus" for x in selected))
        self.assertTrue(
            any(
                x.tag == "organization/autocare_plus" and x.match_source == "alias"
                for x in selected
            )
        )
        self.assertNotIn("AutoCare Plus", ctx.tag_pool)
        self.assertNotIn("alias:organization/autocare_plus:autocare_plus", engine.kg)


if __name__ == "__main__":
    unittest.main()
