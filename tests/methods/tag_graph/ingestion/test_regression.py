import hashlib
import unittest
from src.methods.tag_graph.ingestion.prompts import format_group_resolution_prompt
from src.methods.tag_graph.ingestion.tag_grouping import build_tag_resolution_groups
from src.methods.tag_graph.prompts import (
    format_assistant_concept_prompt,
    format_concept_mapping_prompt,
    format_user_concept_prompt,
)


class TestPromptHashRegression(unittest.TestCase):
    def test_prompt_hashes(self):
        user_text = "hello there"
        history_context = "yesterday: user: hi, assistant: hello"
        assistant_text = "how can I help you?"
        candidates = [
            {"id": "c1", "type": "fact", "category": "what", "content": "user likes coffee", "evidence": "I love coffee"},
            {"id": "c2", "type": "preference", "category": "what", "content": "user hates tea", "evidence": "I hate tea"}
        ]
        current_tags = ["food/coffee", "food/tea"]
        proposed_mappings = [
            {"candidate_id": "c1", "candidate_content": "user likes coffee", "candidate_type": "fact", "category": "what", "tag": "food/coffee"},
            {"candidate_id": "c2", "candidate_content": "user hates tea", "candidate_type": "preference", "category": "what", "tag": "food/tea"}
        ]

        p1 = format_user_concept_prompt(user_text, history_context)
        p2 = format_assistant_concept_prompt(user_text, assistant_text)
        p3 = format_concept_mapping_prompt(candidates, current_tags, user_text, assistant_text)

        groups = build_tag_resolution_groups(proposed_mappings=proposed_mappings, current_tags=current_tags)
        self.assertEqual(len(groups), 2)
        p4 = format_group_resolution_prompt(group=groups[0], proposed_mappings=proposed_mappings)

        self.assertEqual(hashlib.sha1(p1.encode("utf-8")).hexdigest(), "62471ca4dc20cc4af38fd40192744b4054b99116")
        self.assertEqual(hashlib.sha1(p2.encode("utf-8")).hexdigest(), "30a10b72cefb0aa7aedad783eedb5f437bbf0eed")
        self.assertEqual(hashlib.sha1(p3.encode("utf-8")).hexdigest(), "004a349e42e9282024f8e4be7f005ac4c2c44b77")
        self.assertTrue(len(p4) > 0)


if __name__ == "__main__":
    unittest.main()
