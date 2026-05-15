import unittest
from src.methods.tag_graph.ontology import parse_ontology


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

        # Verify full path IDs (depending on implementation, may be "Company/Tech/Apple")
        self.assertIn("company/tech/apple", graph.nodes)
        self.assertIn("company/tech", graph.nodes)

        # Verify parent-child edges
        self.assertTrue(graph.has_edge("company/tech", "company/tech/apple"))


if __name__ == "__main__":
    unittest.main()
