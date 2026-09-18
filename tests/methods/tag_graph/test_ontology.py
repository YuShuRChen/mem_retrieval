import unittest
import sys
from pathlib import Path

# Ensure project root is in sys.path
_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.methods.tag_graph.graph import OntologyGraph
from src.methods.tag_graph.ontology import parse_ontology, to_markdown, normalize_alias


class TestOntology(unittest.TestCase):
    def test_path_hierarchy(self):
        text = """
- Company
    - Tech
        - Apple
- Person
    - Michael
"""
        graph = parse_ontology(text)

        # Verify full path IDs
        self.assertIn("company/tech/apple", graph.nodes)
        self.assertIn("company/tech", graph.nodes)
        self.assertIn("person/michael", graph.nodes)

        # Verify parent-child edges
        self.assertTrue(graph.has_edge("company/tech", "company/tech/apple"))
        self.assertTrue(graph.has_edge("person", "person/michael"))

    def test_aliases(self):
        text = """
- fruit
    - apple
        - @alias Malus
"""
        graph = parse_ontology(text)
        alias_node_id = "alias:fruit/apple:malus"
        self.assertIn(alias_node_id, graph.nodes)
        self.assertEqual(graph.nodes[alias_node_id]["type"], "alias")
        self.assertEqual(graph.nodes[alias_node_id]["label"], "Malus")
        self.assertEqual(graph.nodes[alias_node_id]["canonical"], "fruit/apple")
        self.assertTrue(graph.has_edge(alias_node_id, "fruit/apple"))

    def test_persistence_roundtrip(self):
        original_text = "- company\n    - tech\n        - apple\n- person\n    - michael"

        # Text -> Graph
        graph = parse_ontology(original_text)

        # Graph -> Text
        generated_text = to_markdown(graph)

        # Verify they match
        self.assertEqual(generated_text.strip(), original_text.strip())

    def test_mixed_indentation(self):
        # 4 spaces vs tabs
        text = "-\troot\n    - child"
        graph = parse_ontology(text)
        self.assertIn("root/child", graph.nodes)


class TestStage1OntologyAliases(unittest.TestCase):
    def test_1_canonical_parse(self):
        text = "- company\n    - apple"
        onto = OntologyGraph()
        onto.parse(text)
        self.assertEqual(onto.get_all_tags(), ["company", "company/apple"])
        self.assertEqual(onto.resolve("company/apple"), ["company/apple"])

    def test_2_alias_parse(self):
        text = """- organization
    - autocare_plus
        - @alias AutoCare Plus"""
        onto = OntologyGraph()
        onto.parse(text)

        self.assertIn("organization/autocare_plus", onto.get_all_tags())
        self.assertNotIn("AutoCare Plus", onto.get_all_tags())
        self.assertEqual(onto.get_aliases("organization/autocare_plus"), ["AutoCare Plus"])
        self.assertEqual(onto.resolve("AutoCare Plus"), ["organization/autocare_plus"])

    def test_3_spaces_punctuation_unicode(self):
        text = """- entities
    - autocare
        - @alias AutoCare Plus
    - person
        - @alias Señora Martinez
    - bakery
        - @alias Carlo's Bakery
    - db
        - @alias PostgreSQL
    - custom
        - @alias Mike's Custom Builds"""
        onto = OntologyGraph()
        onto.parse(text)

        self.assertEqual(onto.resolve("AutoCare Plus"), ["entities/autocare"])
        self.assertEqual(onto.resolve("Señora Martinez"), ["entities/person"])
        self.assertEqual(onto.resolve("Carlo's Bakery"), ["entities/bakery"])
        self.assertEqual(onto.resolve("PostgreSQL"), ["entities/db"])
        self.assertEqual(onto.resolve("Mike's Custom Builds"), ["entities/custom"])

    def test_4_parse_serialize_roundtrip(self):
        text = """- organization
    - autocare_plus
        - @alias AutoCare Plus
        - @alias AutoCare"""
        onto = OntologyGraph()
        onto.parse(text)
        serialized = onto.to_markdown()

        onto2 = OntologyGraph()
        onto2.parse(serialized)

        self.assertEqual(onto.get_all_tags(), onto2.get_all_tags())
        self.assertEqual(onto.get_aliases("organization/autocare_plus"), onto2.get_aliases("organization/autocare_plus"))
        self.assertEqual(onto2.resolve("AutoCare Plus"), ["organization/autocare_plus"])

    def test_5_legacy_postfix_parsing(self):
        text = """- organization
    - autocare_plus
        - AutoCare Plus @alias"""
        onto = OntologyGraph()
        onto.parse(text)

        self.assertEqual(onto.get_aliases("organization/autocare_plus"), ["AutoCare Plus"])
        self.assertEqual(onto.resolve("AutoCare Plus"), ["organization/autocare_plus"])

        serialized = onto.to_markdown()
        self.assertIn("- @alias AutoCare Plus", serialized)
        self.assertNotIn("@alias\n", serialized)

    def test_6_resolution_order_and_canonical_only(self):
        text = """- organization
    - autocare_plus
        - @alias AutoCare Plus"""
        onto = OntologyGraph()
        onto.parse(text)

        res_path = onto.resolve("organization/autocare_plus")
        res_alias = onto.resolve("AutoCare Plus")
        res_suffix = onto.resolve("autocare_plus")

        self.assertEqual(res_path, ["organization/autocare_plus"])
        self.assertEqual(res_alias, ["organization/autocare_plus"])
        self.assertEqual(res_suffix, ["organization/autocare_plus"])

        for r in res_alias:
            self.assertFalse(onto.is_alias(r))

    def test_7_idempotency(self):
        onto = OntologyGraph()
        onto.add_tag("organization/autocare_plus")

        added_1 = onto.add_alias("organization/autocare_plus", "AutoCare Plus")
        self.assertTrue(added_1)

        added_2 = onto.add_alias("organization/autocare_plus", "AutoCare Plus")
        self.assertFalse(added_2)

        self.assertEqual(onto.get_aliases("organization/autocare_plus"), ["AutoCare Plus"])

    def test_8_invalid_alias(self):
        text = "- @alias RootAlias"
        onto = OntologyGraph()
        with self.assertRaises(ValueError):
            onto.parse(text)

        onto_clean = OntologyGraph()
        with self.assertRaises(ValueError):
            onto_clean.add_alias("nonexistent/tag", "Some Alias")

    def test_9_alias_nodes_never_returned_as_canonical(self):
        onto = OntologyGraph()
        onto.add_tag("organization/autocare_plus")
        onto.add_alias("organization/autocare_plus", "AutoCare Plus")

        resolved = onto.resolve("AutoCare Plus")
        self.assertEqual(resolved, ["organization/autocare_plus"])
        self.assertFalse(onto.is_alias(resolved[0]))

    def test_stage_1_completion_criterion(self):
        ontology = OntologyGraph()
        ontology.add_tag("organization/autocare_plus")
        ontology.add_alias(
            "organization/autocare_plus",
            "AutoCare Plus",
        )

        self.assertEqual(
            ontology.resolve("AutoCare Plus"),
            ["organization/autocare_plus"]
        )

        serialized = ontology.to_markdown()
        new_ontology = OntologyGraph()
        new_ontology.parse(serialized)

        self.assertEqual(
            new_ontology.resolve("AutoCare Plus"),
            ["organization/autocare_plus"]
        )


class TestStage2AliasIsolation(unittest.TestCase):
    def setUp(self):
        from datetime import date
        from src.methods.tag_graph.models import Note, FiveWs, NA
        from src.methods.tag_graph.graph import GraphEngine

        self.ontology_text = (
            "- organization\n"
            "    - autocare_plus\n"
            "- event\n"
            "    - workshop\n"
        )
        self.notes = [
            Note(
                path=Path("note1.md"),
                date=date(2026, 1, 10),
                turn=1,
                content="Visited AutoCare Plus workshop.",
                tags=[("who", "organization/autocare_plus"), ("what", "event/workshop")],
                five_ws=FiveWs(who=["organization/autocare_plus"], what=["event/workshop"], when=[NA], where=[NA], why=[NA]),
                extra_tags=[]
            )
        ]
        self.engine = GraphEngine()
        self.engine.build(self.notes, self.ontology_text)

    def test_1_alias_creation_does_not_change_tag_pool(self):
        ctx_before = self.engine.get_retrieval_context()
        pool_before = ctx_before.tag_pool

        self.engine.ontology.add_alias("organization/autocare_plus", "AutoCare Plus")
        self.engine.retrieval_context = None
        ctx_after = self.engine.get_retrieval_context()

        self.assertEqual(pool_before, ctx_after.tag_pool)
        self.assertNotIn("alias:organization/autocare_plus:autocare_plus", ctx_after.tag_pool)

    def test_2_3_corpus_stats_unchanged_by_alias(self):
        ctx1 = self.engine.get_retrieval_context()
        df_before = ctx1.all_notes.complete_tag_document_frequency
        token_df_before = ctx1.all_notes.tag_token_document_frequency

        self.engine.ontology.add_alias("organization/autocare_plus", "AutoCare Plus")
        self.engine.ontology.add_alias("organization/autocare_plus", "Auto Care Plus")
        self.engine.retrieval_context = None
        ctx2 = self.engine.get_retrieval_context()

        self.assertEqual(df_before, ctx2.all_notes.complete_tag_document_frequency)
        self.assertEqual(token_df_before, ctx2.all_notes.tag_token_document_frequency)

    def test_4_5_alias_nodes_never_receive_kg_edges(self):
        self.engine.ontology.add_alias("organization/autocare_plus", "AutoCare Plus")

        for node, data in self.engine.kg.nodes(data=True):
            self.assertFalse(str(node).startswith("alias:"))
            self.assertNotEqual(data.get("kind"), "alias")

        for u, v in self.engine.kg.edges():
            self.assertFalse(str(u).startswith("alias:"))
            self.assertFalse(str(v).startswith("alias:"))

    def test_6_7_ontology_bfs_ignores_alias_edges(self):
        from src.methods.tag_graph.retrieval.ontology_expansion import get_related_tags_with_distances, get_directional_relationship

        self.engine.ontology.add_alias("organization/autocare_plus", "AutoCare Plus")
        related = get_related_tags_with_distances(self.engine.ontology.graph, "organization/autocare_plus", max_dist=2)

        for tag in related:
            self.assertFalse(tag.startswith("alias:"))

        rel = get_directional_relationship("organization/autocare_plus", "alias:organization/autocare_plus:autocare_plus", self.engine.ontology.graph)
        self.assertEqual(rel, "unrelated")

    def test_8_9_prompts_filtering_never_returns_alias_node_ids(self):
        from src.methods.tag_graph.ingestion.prompts import filter_ontology_for_ingestion
        from src.methods.tag_graph.ingestion.tag_grouping import build_tag_resolution_groups

        self.engine.ontology.add_alias("organization/autocare_plus", "AutoCare Plus")
        tags_in_onto = list(self.engine.ontology.graph.nodes)

        filtered_ing = filter_ontology_for_ingestion("autocare plus", "workshop", tags_in_onto)
        props = [{
            "candidate_id": "u1",
            "candidate_content": "autocare plus",
            "candidate_type": "entity",
            "category": "who",
            "tag": "organization/autocare_plus",
        }]
        groups = build_tag_resolution_groups(proposed_mappings=props, current_tags=tags_in_onto)

        for t in filtered_ing:
            self.assertFalse(t.startswith("alias:"))
        for g in groups:
            for alt in g.existing_alternatives:
                self.assertFalse(alt.tag.startswith("alias:"))

    def test_10_retrieval_results_identical_before_and_after_aliases(self):
        hits_before = self.engine.search("AutoCare workshop", k=5)

        self.engine.ontology.add_alias("organization/autocare_plus", "AutoCare Plus")
        self.engine.ontology.add_alias("organization/autocare_plus", "Auto Care Plus")
        self.engine.ontology.add_alias("event/workshop", "Training Session")

        hits_after = self.engine.search("AutoCare workshop", k=5)

        self.assertEqual(len(hits_before), len(hits_after))
        for h1, h2 in zip(hits_before, hits_after):
            self.assertEqual(h1.path, h2.path)
            self.assertAlmostEqual(h1.score, h2.score)

    def test_stage_2_completion_criterion(self):
        ctx_before = self.engine.get_retrieval_context()
        tag_pool_before = ctx_before.tag_pool
        df_before = ctx_before.all_notes.complete_tag_document_frequency
        token_df_before = ctx_before.all_notes.tag_token_document_frequency
        edges_before = sorted(list(self.engine.kg.edges()))
        hits_before = self.engine.search("workshop", k=5)

        self.engine.ontology.add_alias(
            "organization/autocare_plus",
            "AutoCare Plus",
        )
        self.engine.ontology.add_alias(
            "organization/autocare_plus",
            "Auto Care Plus",
        )
        self.engine.retrieval_context = None

        ctx_after = self.engine.get_retrieval_context()
        edges_after = sorted(list(self.engine.kg.edges()))
        hits_after = self.engine.search("workshop", k=5)

        self.assertEqual(tag_pool_before, ctx_after.tag_pool)
        self.assertEqual(df_before, ctx_after.all_notes.complete_tag_document_frequency)
        self.assertEqual(token_df_before, ctx_after.all_notes.tag_token_document_frequency)
        self.assertEqual(edges_before, edges_after)
        self.assertEqual([h.path for h in hits_before], [h.path for h in hits_after])
        self.assertEqual([h.score for h in hits_before], [h.score for h in hits_after])


if __name__ == "__main__":
    unittest.main()
