import unittest
import hashlib
from src.methods.tag_graph.prompts import (
    format_user_concept_prompt,
    format_assistant_concept_prompt,
    format_concept_mapping_prompt,
    format_pruning_prompt
)

class TestPromptHashRegression(unittest.TestCase):
    def test_prompt_hashes(self):
        user_text = "hello there"
        history_context = "yesterday: user: hi, assistant: hello"
        assistant_text = "how can I help you?"
        candidates = [
            {"id": "c1", "type": "fact", "content": "user likes coffee", "evidence": "I love coffee"},
            {"id": "c2", "type": "preference", "content": "user hates tea", "evidence": "I hate tea"}
        ]
        current_tags = ["food/coffee", "food/tea"]
        proposed_mappings = [
            {"candidate_id": "c1", "category": "what", "tag": "food/coffee"},
            {"candidate_id": "c2", "category": "what", "tag": "food/tea"}
        ]

        p1 = format_user_concept_prompt(user_text, history_context)
        p2 = format_assistant_concept_prompt(user_text, assistant_text)
        p3 = format_concept_mapping_prompt(candidates, current_tags, user_text, assistant_text)
        p4 = format_pruning_prompt(proposed_mappings, current_tags)

        self.assertEqual(hashlib.sha1(p1.encode("utf-8")).hexdigest(), "2e25f7131c51def4dd2ac723b1b50c5a986aa871")
        self.assertEqual(hashlib.sha1(p2.encode("utf-8")).hexdigest(), "7f66f249f348372f0e1b9a81c51c82cb07916b96")
        self.assertEqual(hashlib.sha1(p3.encode("utf-8")).hexdigest(), "2515ecb9f7bd0a298d48f3a6a0c600028ffbc50c")
        self.assertEqual(hashlib.sha1(p4.encode("utf-8")).hexdigest(), "894b71879090b9ba197902cab48f799a89a937ca")
