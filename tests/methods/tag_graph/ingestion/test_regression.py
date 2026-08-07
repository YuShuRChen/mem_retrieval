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

        self.assertEqual(hashlib.sha1(p1.encode("utf-8")).hexdigest(), "4ed84d679119fd27562caea253993946edaaf45c")
        self.assertEqual(hashlib.sha1(p2.encode("utf-8")).hexdigest(), "23ca33e28a3cf06ae2a559eaa9100cd085d6fb77")
        self.assertEqual(hashlib.sha1(p3.encode("utf-8")).hexdigest(), "41a64b56e934fe9941e9d00930ad98abd3ea8072")
        self.assertEqual(hashlib.sha1(p4.encode("utf-8")).hexdigest(), "ed91a86338f061dcc1f1b163fa5e5928a0bd2a93")
