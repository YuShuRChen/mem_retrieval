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
            {"id": "c1", "type": "fact", "category": "what", "content": "user likes coffee", "evidence": "I love coffee"},
            {"id": "c2", "type": "preference", "category": "what", "content": "user hates tea", "evidence": "I hate tea"}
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

        self.assertEqual(hashlib.sha1(p1.encode("utf-8")).hexdigest(), "a9b51a876f9c9e781f0c69b4f1510a2f3d3c0924")
        self.assertEqual(hashlib.sha1(p2.encode("utf-8")).hexdigest(), "990aeffcece203bbc320b8dd5013a834fc7351a7")
        self.assertEqual(hashlib.sha1(p3.encode("utf-8")).hexdigest(), "ec979fba02a42aa68ddc9b057229a37c8eb8d6d2")
        self.assertEqual(hashlib.sha1(p4.encode("utf-8")).hexdigest(), "70a4d927fcf7a1608cebebf71070f8cc8e548312")
