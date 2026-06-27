import unittest
import sys
from pathlib import Path

# Ensure project root is in sys.path
_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.methods.tag_graph.ontology import parse_ontology, to_markdown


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
- Fruit
    - Apple
    - @alias Malus
"""
        graph = parse_ontology(text)
        
        # Malus should be an alias of fruit/apple? 
        # Wait, looking at the code: parent_tag is stack[-1][1]
        # In this text: malus will be child of fruit.
        self.assertIn("fruit/malus", graph.nodes)
        self.assertEqual(graph.nodes["fruit/malus"]["type"], "alias")
        self.assertTrue(graph.has_edge("fruit/malus", "fruit")) # alias-of

    def test_persistence_roundtrip(self):
        original_text = "- company\n    - tech\n        - apple\n- person\n    - michael"
        
        # Text -> Graph
        graph = parse_ontology(original_text)
        
        # Graph -> Text
        generated_text = to_markdown(graph)
        
        # Verify they match (modulo sorting/whitespace)
        self.assertEqual(generated_text.strip(), original_text.strip())

    def test_mixed_indentation(self):
        # 4 spaces vs tabs
        text = "-\troot\n    - child"
        graph = parse_ontology(text)
        self.assertIn("root/child", graph.nodes)


if __name__ == "__main__":
    unittest.main()
