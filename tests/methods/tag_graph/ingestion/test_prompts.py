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
from src.methods.tag_graph.ingestion.prompts import (
    filter_ontology_for_ingestion,
    filter_ontology_for_pruning,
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

    def test_pass1_defines_preference_boundary(self):
        prompt = format_user_concept_prompt("test", "")

        self.assertIn("### Preference Classification", prompt)
        self.assertIn('"I prefer running to cycling."', prompt)
        self.assertIn(
            '"Please keep your answers concise from now on."',
            prompt,
        )
        self.assertIn('"Summarize this file in bullets."', prompt)
        self.assertIn(
            "a current-task instruction, not a durable preference",
            prompt,
        )
        self.assertIn(
            "do not infer recurring scope when none is stated",
            prompt,
        )

    def test_pass2_assistant_concept_prompt(self):
        p1 = format_assistant_concept_prompt("hello", "東京")
        self.assertIn("hello", p1)
        self.assertIn("東京", p1)
        self.assertIn("Return no more than 12 concepts", p1)
        self.assertIn(
            "not an exhaustive\noutline of the response",
            p1,
        )
        self.assertIn(
            "do not create a separate concept for every routine",
            p1,
        )
        self.assertIn(
            "Do not classify ordinary facts, recommendations",
            p1,
        )

    def test_pass3_concept_mapping_prompt(self):
        candidates = [
            {"id": "u1", "type": "fact", "category": "what", "content": "swimming", "evidence": "I like swimming"},
            {"id": "a1", "type": "preference", "category": "what", "content": "running", "evidence": "He likes running"}
        ]

        original_candidates = json.loads(json.dumps(candidates))
        tags = ["activity/swimming", "activity/running", "food/apple"]
        
        # Verify candidate ordering & formatting
        p1 = format_concept_mapping_prompt(candidates, tags, "I like swimming", "He likes running")
        self.assertIn("activity/running", p1)
        self.assertIn("activity/swimming", p1)
        self.assertNotIn("food/apple", p1) # Filtered out since apple is not in context tokens
        self.assertIn('"id": "u1"', p1)
        self.assertIn('"type": "preference"', p1)
        self.assertIn('"content": "running"', p1)
        self.assertNotIn('"evidence":', p1)
        self.assertIn(
            "map what the preference concerns to its ordinary",
            p1,
        )
        self.assertIn(
            "do not mechanically copy it into\n"
            "the tag",
            p1,
        )
        self.assertIn("ownership/tesla", p1)
        self.assertIn('"tag": "activity/running"', p1)
        self.assertIn("fruit/apple", p1)
        self.assertIn("company/apple", p1)
        self.assertIn("Anticipate semantic ambiguity", p1)
        self.assertIn(
            "does not appear in the current candidates or existing\n"
            "ontology",
            p1,
        )
        self.assertIn(
            "Do not guess a domain that the candidate does not support",
            p1,
        )
        self.assertEqual(candidates, original_candidates)

    def test_pass4_pruning_prompt(self):
        proposed_mappings = [
            {"candidate_id": "u1", "candidate_content": "swimming", "candidate_type": "fact", "category": "what", "tag": "activity/swimming"}
        ]
        tags = ["activity/swimming"]
        p1 = format_pruning_prompt(proposed_mappings, tags)
        self.assertIn("activity/swimming", p1)
        self.assertIn('"candidate_id": "u1"', p1)
        self.assertIn(
            "Every supplied candidate ID must appear exactly once",
            p1,
        )
        self.assertIn(
            '"tag": "software/postgresql"',
            p1,
        )
        self.assertIn(
            '"candidate_ids": ["u1", "a1"]',
            p1,
        )
        self.assertIn("Never use tags as JSON object\nkeys", p1)
        self.assertNotIn('"candidate_content"', p1)
        self.assertNotIn('"category"', p1)

    def test_pass4_filters_to_relevant_paths_siblings_and_ancestors(self):
        proposed_mappings = [
            {
                "candidate_id": "u1",
                "candidate_content": "morning running",
                "candidate_type": "activity",
                "category": "what",
                "tag": "activity/exercise/jogging",
            }
        ]
        tags = [
            "activity",
            "activity/exercise",
            "activity/exercise/running",
            "activity/exercise/swimming",
            "activity/recreation/hiking",
            "time",
            "time/morning",
            "food",
            "food/sushi",
        ]

        filtered = filter_ontology_for_pruning(
            proposed_mappings,
            tags,
        )

        self.assertIn("activity", filtered)
        self.assertIn("activity/exercise", filtered)
        self.assertIn("activity/exercise/running", filtered)
        self.assertIn("activity/exercise/swimming", filtered)
        self.assertNotIn("time", filtered)
        self.assertNotIn("time/morning", filtered)
        self.assertNotIn("food", filtered)
        self.assertNotIn("food/sushi", filtered)

        prompt = format_pruning_prompt(proposed_mappings, tags)
        ontology_section = prompt.split(
            "Relevant existing ontology candidates:",
            1,
        )[1].split(
            "Proposed mappings:",
            1,
        )[0]
        self.assertIn("activity/exercise/swimming", ontology_section)
        self.assertNotIn("food/sushi", ontology_section)

    def test_pass3_intermediary_match_includes_bounded_children(self):
        tags = [
            "activity/exercise/running",
            "activity/exercise/swimming",
            "activity/recreation/hiking",
            "food/sushi",
        ]

        filtered = filter_ontology_for_ingestion(
            "exercise routine",
            "",
            tags,
        )

        self.assertIn("activity/exercise", filtered)
        self.assertIn("activity/exercise/running", filtered)
        self.assertIn("activity/exercise/swimming", filtered)
        self.assertNotIn("activity/recreation/hiking", filtered)
        self.assertNotIn("food/sushi", filtered)

    def test_pass3_excludes_preference_index_paths_from_ontology(self):
        candidates = [
            {
                "id": "u1",
                "type": "preference",
                "category": "what",
                "content": "prefers running",
                "evidence": "I prefer running",
            }
        ]
        tags = [
            "activity/running",
            "preference/activity/running",
            "preference/running",
        ]

        filtered = filter_ontology_for_ingestion(
            "I prefer running",
            "",
            tags,
        )
        prompt = format_concept_mapping_prompt(
            candidates,
            tags,
            "I prefer running",
            "",
        )
        ontology_section = prompt.split(
            "Existing ontology candidates:",
            1,
        )[1].split(
            "Memory candidates:",
            1,
        )[0]

        self.assertIn("activity/running", filtered)
        self.assertFalse(
            any(tag.startswith("preference/") for tag in filtered)
        )
        self.assertIn("activity/running", ontology_section)
        self.assertNotIn("preference/activity/running", ontology_section)
        self.assertNotIn("preference/running", ontology_section)

    def test_pass4_excludes_preference_index_paths_from_ontology(self):
        proposed_mappings = [
            {
                "candidate_id": "u1",
                "candidate_type": "preference",
                "tag": "activity/running",
            }
        ]
        tags = [
            "activity/running",
            "preference/activity/running",
            "preference/running",
        ]

        filtered = filter_ontology_for_pruning(proposed_mappings, tags)
        prompt = format_pruning_prompt(proposed_mappings, tags)
        ontology_section = prompt.split(
            "Relevant existing ontology candidates:",
            1,
        )[1].split(
            "Proposed mappings:",
            1,
        )[0]

        self.assertIn("activity/running", filtered)
        self.assertFalse(
            any(tag.startswith("preference/") for tag in filtered)
        )
        self.assertIn("activity/running", ontology_section)
        self.assertNotIn("preference/activity/running", ontology_section)
        self.assertNotIn("preference/running", ontology_section)

    def test_pass4_caps_unrelated_siblings_under_broad_parent(self):
        proposed_mappings = [
            {
                "candidate_id": "u1",
                "candidate_content": "new activity",
                "candidate_type": "activity",
                "category": "what",
                "tag": "activity/new_activity",
            }
        ]
        tags = ["activity"] + [
            f"activity/unrelated_{index}"
            for index in range(100)
        ]

        filtered = filter_ontology_for_pruning(
            proposed_mappings,
            tags,
        )

        self.assertIn("activity", filtered)
        self.assertLessEqual(len(filtered), 13)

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
            {"id": "u1", "type": "fact", "category": "what", "content": "swimming", "evidence": "I like swimming"}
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
