import unittest
import networkx as nx

from src.methods.tag_graph.retrieval.contracts import SelectedQueryTag
from src.methods.tag_graph.retrieval.ontology_expansion import (
    expand_query_tag,
    get_directional_relationship,
    get_tag_branch,
    resolve_node_path,
)


class TestOntologyExpansion(unittest.TestCase):
    def setUp(self):
        self.ontology = nx.DiGraph()
        self.ontology.add_edge("event", "event/lgbtq_support_group")
        self.ontology.add_edge("event/lgbtq_support_group", "event/lgbtq_support_group/attended_lgbtq_support_group")
        self.ontology.add_edge("event", "event/general_group")

    def test_resolve_node_path(self):
        self.assertEqual(
            resolve_node_path("attended_lgbtq_support_group", self.ontology),
            "event/lgbtq_support_group/attended_lgbtq_support_group"
        )

    def test_get_tag_branch(self):
        self.assertEqual(
            get_tag_branch("event/lgbtq_support_group/attended_lgbtq_support_group", self.ontology),
            "event"
        )

    def test_directional_relationships(self):
        q = "event/lgbtq_support_group"
        self.assertEqual(
            get_directional_relationship(q, "event/lgbtq_support_group/attended_lgbtq_support_group", self.ontology),
            "descendant"
        )
        self.assertEqual(
            get_directional_relationship(q, "event", self.ontology),
            "ancestor"
        )
        self.assertEqual(
            get_directional_relationship(q, "event/general_group", self.ontology),
            "sibling"
        )

    def test_expand_query_tag(self):
        sqt = SelectedQueryTag(
            tag="event/lgbtq_support_group",
            weight=1.0,
            match_score=1.0,
            matched_tokens=("lgbtq", "support", "group"),
            token_idf_contributions={},
            branch="event"
        )
        weights = {"direct": 1.0, "descendant": 0.5, "ancestor": 0.2, "sibling": 0.2}
        expanded = expand_query_tag(
            query_tag=sqt,
            ontology=self.ontology,
            max_depth=2,
            enable_siblings=True,
            relationship_weights=weights
        )
        self.assertGreater(len(expanded), 0)


if __name__ == "__main__":
    unittest.main()
