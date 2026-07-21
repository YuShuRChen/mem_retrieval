import unittest
import tempfile
import shutil
from pathlib import Path
from typing import Dict, Any, List
from unittest.mock import patch, MagicMock

from src.methods.tag_graph.ingestion.pruning import (
    prune_mappings,
    PruningStageResult
)
from src.methods.tag_graph.ingestion.stage_runner import IngestionStageRunner, StageRunResult
from src.methods.tag_graph.ingestion.circuit_breaker import StructuralFailureTracker
from src.evaluations.longmemeval_to_taggraph import prune_and_canonicalize_tags

class FakeRunner:
    def __init__(self, text: str, cached: bool = False, is_fatal: bool = False):
        self.text = text
        self.cached = cached
        self.is_fatal = is_fatal
        self.calls = []

    def run(self, **kwargs) -> StageRunResult:
        self.calls.append(kwargs)
        return StageRunResult(text=self.text, parsed={}, cached=self.cached)


class TestPruning(unittest.TestCase):
    def test_successful_pruning(self):
        proposed = [{"candidate_id": "u1", "candidate_content": "swimming", "candidate_type": "fact", "category": "what", "tag": "activity/swimming"}]
        runner = FakeRunner('{"who": [], "what": ["activity/swimming"], "when": [], "where": [], "why": [], "extra": []}')
        
        res = prune_mappings(
            runner=runner,
            proposed_mappings=proposed,
            current_tags=["activity/swimming"]
        )
        
        self.assertEqual(res.tags["what"], ["activity/swimming"])
        self.assertEqual(res.tags["who"], [])
        self.assertFalse(res.cached)
        self.assertEqual(runner.calls[0]["stage"], "pruning")

    def test_missing_categories_filled(self):
        proposed = [{"candidate_id": "u1", "candidate_content": "swimming", "candidate_type": "fact", "category": "what", "tag": "activity/swimming"}]
        runner = FakeRunner('{"what": ["activity/swimming"]}') # Other categories are missing in response
        
        res = prune_mappings(
            runner=runner,
            proposed_mappings=proposed,
            current_tags=["activity/swimming"]
        )
        
        self.assertEqual(res.tags["what"], ["activity/swimming"])
        self.assertEqual(res.tags["who"], [])
        self.assertEqual(res.tags["extra"], [])

    def test_string_category_value(self):
        proposed = [{"candidate_id": "u1", "candidate_content": "swimming", "candidate_type": "fact", "category": "what", "tag": "activity/swimming"}]
        runner = FakeRunner('{"what": "activity/swimming"}') # Scalar string instead of list
        
        res = prune_mappings(
            runner=runner,
            proposed_mappings=proposed,
            current_tags=["activity/swimming"]
        )
        self.assertEqual(res.tags["what"], ["activity/swimming"])

    def test_null_value(self):
        proposed = [{"candidate_id": "u1", "candidate_content": "swimming", "candidate_type": "fact", "category": "what", "tag": "activity/swimming"}]
        runner = FakeRunner('{"what": null}')
        
        res = prune_mappings(
            runner=runner,
            proposed_mappings=proposed,
            current_tags=["activity/swimming"]
        )
        self.assertEqual(res.tags["what"], [])

    def test_unknown_categories_merged_to_extra(self):
        proposed = [{"candidate_id": "u1", "candidate_content": "swimming", "candidate_type": "fact", "category": "what", "tag": "activity/swimming"}]
        # topic is unknown category
        runner = FakeRunner('{"what": [], "topic": ["activity/swimming"], "extra": ["existing/tag"]}')
        
        res = prune_mappings(
            runner=runner,
            proposed_mappings=proposed,
            current_tags=["activity/swimming"]
        )
        # Should merge 'topic' into 'extra' and keep 'existing/tag'
        self.assertIn("activity/swimming", res.tags["extra"])
        self.assertIn("existing/tag", res.tags["extra"])

    def test_empty_proposed_mappings_skip(self):
        runner = FakeRunner('{"what": []}')
        res = prune_mappings(
            runner=runner,
            proposed_mappings=[],
            current_tags=[]
        )
        self.assertEqual(res.tags["what"], [])
        self.assertTrue(res.cached)
        self.assertEqual(len(runner.calls), 0)

    def test_total_pruning_fails_validation(self):
        # If proposed mappings exist, but validator receives response with zero retained tags:
        # validate_pruning_response_generator will raise ValueError!
        from src.methods.tag_graph.ingestion.validation import validate_pruning_response_generator
        
        proposed = [{"candidate_id": "u1", "candidate_content": "swimming", "candidate_type": "fact", "category": "what", "tag": "activity/swimming"}]
        validator = validate_pruning_response_generator(proposed)
        
        empty_response = {"who": [], "what": [], "when": [], "where": [], "why": [], "extra": []}
        with self.assertRaises(ValueError):
            validator(empty_response, soft=False)

    def test_compatibility_wrapper(self):
        from tests.methods.tag_graph.ingestion.test_helpers import ScriptedLLMClient
        import tempfile
        import shutil
        
        temp_dir = tempfile.mkdtemp()
        try:
            proposed = [{"candidate_id": "u1", "candidate_content": "swimming", "candidate_type": "fact", "category": "what", "tag": "activity/swimming"}]
            client = ScriptedLLMClient(['{"who": [], "what": ["activity/swimming"], "when": [], "where": [], "why": [], "extra": [], "_metrics": {"proposed": 1, "retained": 1, "discarded": 0}}'])
            
            res_tags, cached = prune_and_canonicalize_tags(
                llm=client,
                proposed_mappings=proposed,
                current_tags=["activity/swimming"],
                case_dir=Path(temp_dir),
                no_cache=True,
                provider_errors=[]
            )
            
            self.assertEqual(res_tags["what"], ["activity/swimming"])
            self.assertFalse(cached)
        finally:
            shutil.rmtree(temp_dir)
