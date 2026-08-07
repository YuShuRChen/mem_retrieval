"""Unit tests for Stage 6 retrieval-side numeric and short-token safeguards."""

import unittest
from datetime import date
from pathlib import Path

from src.methods.tag_graph.graph import GraphEngine
from src.methods.tag_graph.models import FiveWs, NA, Note
from src.methods.tag_graph.retrieval.config import LocalizedRetrievalConfig
from src.methods.tag_graph.retrieval.query_matching import select_query_tags


class TestStage6NumericSafeguards(unittest.TestCase):
    def setUp(self):
        self.ontology_text = (
            "- quantity\n"
            "    - house_count_3\n"
            "    - house_count_4\n"
            "    - bedroom_count_3\n"
            "- duration\n"
            "    - 3_days\n"
            "- price\n"
            "    - monthly\n"
            "        - 95_usd\n"
            "- percentage\n"
            "    - down_payment_20\n"
            "- time\n"
            "    - 0800\n"
            "- music\n"
            "    - chord\n"
            "        - g\n"
            "- vehicle\n"
            "    - model_3\n"
            "        - @alias Model 3\n"
        )
        self.notes = [
            Note(
                path=Path("note_houses_3.md"),
                date=date(2026, 1, 10),
                turn=1,
                content="Building 3 houses in the subdivision.",
                tags=[("what", "quantity/house_count_3")],
                five_ws=FiveWs(who=[NA], what=["quantity/house_count_3"], when=[NA], where=[NA], why=[NA]),
                extra_tags=[],
            ),
            Note(
                path=Path("note_houses_4.md"),
                date=date(2026, 1, 11),
                turn=2,
                content="Building 4 houses in the next sector.",
                tags=[("what", "quantity/house_count_4")],
                five_ws=FiveWs(who=[NA], what=["quantity/house_count_4"], when=[NA], where=[NA], why=[NA]),
                extra_tags=[],
            ),
            Note(
                path=Path("note_bedrooms_3.md"),
                date=date(2026, 1, 12),
                turn=3,
                content="House features 3 bedrooms and two baths.",
                tags=[("what", "quantity/bedroom_count_3")],
                five_ws=FiveWs(who=[NA], what=["quantity/bedroom_count_3"], when=[NA], where=[NA], why=[NA]),
                extra_tags=[],
            ),
            Note(
                path=Path("note_price.md"),
                date=date(2026, 1, 13),
                turn=4,
                content="Monthly fee is $95 USD.",
                tags=[("what", "price/monthly/95_usd")],
                five_ws=FiveWs(who=[NA], what=["price/monthly/95_usd"], when=[NA], where=[NA], why=[NA]),
                extra_tags=[],
            ),
        ]
        self.engine = GraphEngine()
        self.engine.build(self.notes, self.ontology_text)

    def test_1_numeric_only_collision_rejection(self):
        ctx = self.engine.get_retrieval_context()
        res = select_query_tags(
            query="3",
            context=ctx,
            corpus=ctx.all_notes,
            config=LocalizedRetrievalConfig(),
            preference_only=False,
        )
        selected_tags = [x.tag.lstrip("#what/") for x in res.selected]
        self.assertNotIn("quantity/house_count_3", selected_tags)
        self.assertNotIn("quantity/bedroom_count_3", selected_tags)
        self.assertNotIn("duration/3_days", selected_tags)

    def test_2_context_plus_value_disambiguation(self):
        ctx = self.engine.get_retrieval_context()
        res = select_query_tags(
            query="3 houses",
            context=ctx,
            corpus=ctx.all_notes,
            config=LocalizedRetrievalConfig(),
            preference_only=False,
        )
        self.assertEqual(res.selected[0].tag.lstrip("#").lstrip("what/"), "quantity/house_count_3")

    def test_3_context_without_answer(self):
        ctx = self.engine.get_retrieval_context()
        res = select_query_tags(
            query="How many houses were they building?",
            context=ctx,
            corpus=ctx.all_notes,
            config=LocalizedRetrievalConfig(),
            preference_only=False,
        )
        selected_tags = [x.tag.lstrip("#").lstrip("what/") for x in res.selected]
        self.assertTrue(any("house_count" in tag for tag in selected_tags))

    def test_4_price_safeguard(self):
        ctx = self.engine.get_retrieval_context()
        res_valid = select_query_tags(
            query="$95 monthly membership",
            context=ctx,
            corpus=ctx.all_notes,
            config=LocalizedRetrievalConfig(),
            preference_only=False,
        )
        selected_tags = [x.tag.lstrip("#").lstrip("what/") for x in res_valid.selected]
        self.assertIn("price/monthly/95_usd", selected_tags)

        res_bare = select_query_tags(
            query="95",
            context=ctx,
            corpus=ctx.all_notes,
            config=LocalizedRetrievalConfig(),
            preference_only=False,
        )
        selected_bare = [x.tag.lstrip("#").lstrip("what/") for x in res_bare.selected]
        self.assertNotIn("price/monthly/95_usd", selected_bare)

    def test_5_percentage_safeguard(self):
        ctx = self.engine.get_retrieval_context()
        res_valid = select_query_tags(
            query="20% down payment",
            context=ctx,
            corpus=ctx.all_notes,
            config=LocalizedRetrievalConfig(),
            preference_only=False,
        )
        selected_tags = [x.tag.lstrip("#").lstrip("what/") for x in res_valid.selected]
        self.assertIn("percentage/down_payment_20", selected_tags)

        res_bare = select_query_tags(
            query="20",
            context=ctx,
            corpus=ctx.all_notes,
            config=LocalizedRetrievalConfig(),
            preference_only=False,
        )
        selected_bare = [x.tag.lstrip("#").lstrip("what/") for x in res_bare.selected]
        self.assertNotIn("percentage/down_payment_20", selected_bare)

    def test_6_single_character_short_token_safeguard(self):
        ctx = self.engine.get_retrieval_context()
        res_valid = select_query_tags(
            query="G chord",
            context=ctx,
            corpus=ctx.all_notes,
            config=LocalizedRetrievalConfig(),
            preference_only=False,
        )
        selected_tags = [x.tag.lstrip("#").lstrip("what/") for x in res_valid.selected]
        self.assertIn("music/chord/g", selected_tags)

        res_bare = select_query_tags(
            query="G",
            context=ctx,
            corpus=ctx.all_notes,
            config=LocalizedRetrievalConfig(),
            preference_only=False,
        )
        selected_bare = [x.tag.lstrip("#").lstrip("what/") for x in res_bare.selected]
        self.assertNotIn("music/chord/g", selected_bare)

    def test_7_complete_alias_with_number(self):
        ctx = self.engine.get_retrieval_context()
        res = select_query_tags(
            query="Model 3",
            context=ctx,
            corpus=ctx.all_notes,
            config=LocalizedRetrievalConfig(),
            preference_only=False,
        )
        selected_tags = [x.tag.lstrip("#").lstrip("what/") for x in res.selected]
        self.assertIn("vehicle/model_3", selected_tags)

    def test_stage_6_completion_criterion(self):
        ctx = self.engine.get_retrieval_context()

        # Bare number produces no strong selection
        res1 = select_query_tags(query="3", context=ctx, corpus=ctx.all_notes, config=LocalizedRetrievalConfig(), preference_only=False)
        self.assertEqual([x.tag.lstrip("#").lstrip("what/") for x in res1.selected if "house_count_3" in x.tag or "bedroom_count_3" in x.tag or "3_days" in x.tag], [])

        # Context + value favors exact match
        res2 = select_query_tags(query="3 houses", context=ctx, corpus=ctx.all_notes, config=LocalizedRetrievalConfig(), preference_only=False)
        self.assertEqual(res2.selected[0].tag.lstrip("#").lstrip("what/"), "quantity/house_count_3")

        # Context without answer still surfaces concept
        res3 = select_query_tags(query="how many houses", context=ctx, corpus=ctx.all_notes, config=LocalizedRetrievalConfig(), preference_only=False)
        selected3 = [x.tag.lstrip("#").lstrip("what/") for x in res3.selected]
        self.assertTrue(any("house_count" in tag for tag in selected3))


if __name__ == "__main__":
    unittest.main()
