import unittest
import json
import sys

from src.methods.tag_graph.ingestion.prompts import (
    format_user_concept_prompt,
    format_assistant_concept_prompt,
    format_concept_mapping_prompt,
    format_pruning_prompt,
    USER_CONCEPT_PROMPT,
    ASSISTANT_CONCEPT_PROMPT,
    CONCEPT_MAPPING_PROMPT,
    PRUNING_PROMPT
)

# Compatibility facade import for testing
from src.methods.tag_graph.prompts import (
    format_user_concept_prompt as old_user,
    format_assistant_concept_prompt as old_assistant,
    format_concept_mapping_prompt as old_mapping,
    format_pruning_prompt as old_pruning,
)


class TestPrompts(unittest.TestCase):
    def test_pass1_user_concept_prompt(self):
        # Empty history
        p1 = format_user_concept_prompt("hello", "")
        self.assertIn("None", p1)
        self.assertIn("hello", p1)
        self.assertTrue(p1.endswith("hello\n"))

        # Non-empty history
        p2 = format_user_concept_prompt("hello", "User: hi\nAssistant: hello")
        self.assertIn("User: hi\nAssistant: hello", p2)
        
        # Unicode, brackets, code block text
        p3 = format_user_concept_prompt("café {mock_code}", "")
        self.assertIn("café {mock_code}", p3)

    def test_pass2_assistant_concept_prompt(self):
        p1 = format_assistant_concept_prompt("hello", "東京")
        self.assertIn("hello", p1)
        self.assertIn("東京", p1)

    def test_pass3_concept_mapping_prompt(self):
        candidates = [
            {"id": "u1", "type": "fact", "content": "swimming", "evidence": "I like swimming"},
            {"id": "a1", "type": "preference", "content": "running", "evidence": "He likes running"}
        ]
        tags = ["activity/swimming", "activity/running", "food/apple"]
        
        # Verify candidate ordering & formatting
        p1 = format_concept_mapping_prompt(candidates, tags, "I like swimming", "He likes running")
        self.assertIn("activity/running", p1)
        self.assertIn("activity/swimming", p1)
        self.assertNotIn("food/apple", p1) # Filtered out since apple is not in context tokens
        self.assertIn('"candidate_id": "u1"', p1)

    def test_pass4_pruning_prompt(self):
        proposed_mappings = [
            {"candidate_id": "u1", "candidate_content": "swimming", "candidate_type": "fact", "category": "what", "tag": "activity/swimming"}
        ]
        tags = ["activity/swimming"]
        p1 = format_pruning_prompt(proposed_mappings, tags)
        self.assertIn("activity/swimming", p1)
        self.assertIn('"candidate_id": "u1"', p1)

    def test_exact_regression_fixtures(self):
        # Test Pass 1 template exact format structure
        p1 = format_user_concept_prompt("test", "User: prev")
        expected_user = USER_CONCEPT_PROMPT.format(
            history="User: prev",
            text_user="test"
        )
        self.assertEqual(p1, expected_user)

        # Test Pass 2 template exact format structure
        p2 = format_assistant_concept_prompt("user", "assist")
        expected_assist = ASSISTANT_CONCEPT_PROMPT.format(
            text_user="user",
            text_assistant="assist"
        )
        self.assertEqual(p2, expected_assist)

    def test_compatibility_import_matches(self):
        candidates = [
            {"id": "u1", "type": "fact", "content": "swimming", "evidence": "I like swimming"}
        ]
        tags = ["activity/swimming"]
        
        # Pass 1
        self.assertEqual(format_user_concept_prompt("u", "h"), old_user("u", "h"))
        # Pass 2
        self.assertEqual(format_assistant_concept_prompt("u", "a"), old_assistant("u", "a"))
        # Pass 3
        self.assertEqual(format_concept_mapping_prompt(candidates, tags, "u", "a"), old_mapping(candidates, tags, "u", "a"))
        # Pass 4
        self.assertEqual(format_pruning_prompt(candidates, tags), old_pruning(candidates, tags))

    def test_dependency_isolation(self):
        # Check that prompts does not import evaluations or database modules
        for mod_name in list(sys.modules.keys()):
            if mod_name.startswith("src.methods.tag_graph.ingestion.prompts"):
                mod = sys.modules[mod_name]
                # Ensure no forbidden modules are in mod's globals or imports
                for name, value in getattr(mod, "__dict__", {}).items():
                    if hasattr(value, "__name__"):
                        self.assertFalse(value.__name__.startswith("src.evaluations"))
                        self.assertFalse(value.__name__.startswith("src.methods.tag_graph.notes"))
