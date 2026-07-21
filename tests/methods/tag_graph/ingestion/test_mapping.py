import unittest
from pathlib import Path
from typing import Dict, Any, List
from unittest.mock import patch, MagicMock

from src.methods.tag_graph.ingestion.mapping import (
    map_concepts,
    enrich_mappings,
    MappingStageResult
)
from src.methods.tag_graph.ingestion.stage_runner import IngestionStageRunner, StageRunResult
from src.methods.tag_graph.ingestion.circuit_breaker import StructuralFailureTracker
from src.evaluations.longmemeval_to_taggraph import map_concepts_to_proposed_tags

class FakeRunner:
    def __init__(self, text: str, cached: bool = False, is_fatal: bool = False):
        self.text = text
        self.cached = cached
        self.is_fatal = is_fatal
        self.calls = []

    def run(self, **kwargs) -> StageRunResult:
        self.calls.append(kwargs)
        return StageRunResult(text=self.text, parsed={}, cached=self.cached)


class TestMapping(unittest.TestCase):
    def test_successful_mapping(self):
        candidates = [{"id": "u1", "type": "fact", "content": "swimming", "evidence": "I like swimming"}]
        runner = FakeRunner('{"mappings": [{"candidate_id": "u1", "category": "what", "tag": "activity/swimming"}]}')
        
        res = map_concepts(
            runner=runner,
            candidates=candidates,
            current_tags=["activity/swimming"],
            user_text="I like swimming",
            assistant_text=""
        )
        
        self.assertEqual(len(res.mappings), 1)
        self.assertEqual(res.mappings[0]["candidate_id"], "u1")
        self.assertEqual(res.mappings[0]["category"], "what")
        self.assertEqual(res.mappings[0]["tag"], "activity/swimming")
        self.assertFalse(res.cached)
        self.assertEqual(runner.calls[0]["stage"], "mappings")
        self.assertEqual(runner.calls[0]["expected_keys"], "mappings")

    def test_category_normalization(self):
        candidates = [{"id": "u1", "type": "fact", "content": "swimming", "evidence": "I like swimming"}]
        runner = FakeRunner('{"mappings": [{"candidate_id": "u1", "category": " WHAT  ", "tag": "activity/swimming"}]}')
        
        res = map_concepts(
            runner=runner,
            candidates=candidates,
            current_tags=["activity/swimming"],
            user_text="I like swimming",
            assistant_text=""
        )
        self.assertEqual(res.mappings[0]["category"], "what")

    def test_category_fallback_to_extra(self):
        candidates = [{"id": "u1", "type": "fact", "content": "swimming", "evidence": "I like swimming"}]
        runner = FakeRunner('{"mappings": [{"candidate_id": "u1", "category": "unknown_category", "tag": "activity/swimming"}]}')
        
        res = map_concepts(
            runner=runner,
            candidates=candidates,
            current_tags=["activity/swimming"],
            user_text="I like swimming",
            assistant_text=""
        )
        self.assertEqual(res.mappings[0]["category"], "extra")

    def test_enrich_mappings(self):
        candidates = [
            {"id": "u1", "type": "fact", "content": "swimming", "evidence": "I like swimming"},
            {"id": "a1", "type": "preference", "content": "running", "evidence": "He likes running"}
        ]
        mappings = [
            {"candidate_id": "u1", "category": "what", "tag": "activity/swimming"},
            {"candidate_id": "a1", "category": "what", "tag": "activity/running"},
            {"candidate_id": "nonexistent", "category": "what", "tag": "activity/flying"}
        ]
        
        enriched = enrich_mappings(mappings, candidates)
        self.assertEqual(len(enriched), 2)
        
        self.assertEqual(enriched[0]["candidate_id"], "u1")
        self.assertEqual(enriched[0]["candidate_content"], "swimming")
        self.assertEqual(enriched[0]["candidate_type"], "fact")
        self.assertEqual(enriched[0]["category"], "what")
        self.assertEqual(enriched[0]["tag"], "activity/swimming")

        self.assertEqual(enriched[1]["candidate_id"], "a1")
        self.assertEqual(enriched[1]["candidate_content"], "running")
        self.assertEqual(enriched[1]["candidate_type"], "preference")
        self.assertEqual(enriched[1]["category"], "what")
        self.assertEqual(enriched[1]["tag"], "activity/running")

    def test_empty_candidates_skip(self):
        runner = FakeRunner('{"mappings": []}')
        res = map_concepts(
            runner=runner,
            candidates=[],
            current_tags=[],
            user_text="",
            assistant_text=""
        )
        self.assertEqual(res.mappings, [])
        self.assertTrue(res.cached)
        self.assertEqual(len(runner.calls), 0)

    def test_compatibility_wrapper(self):
        from tests.methods.tag_graph.ingestion.test_helpers import ScriptedLLMClient
        import tempfile
        import shutil
        
        temp_dir = tempfile.mkdtemp()
        try:
            candidates = [{"id": "u1", "type": "fact", "content": "swimming", "evidence": "I like swimming"}]
            client = ScriptedLLMClient(['{"mappings": [{"candidate_id": "u1", "category": "what", "tag": "activity/swimming"}], "_metrics": {"proposed": 1, "retained": 1, "expected_candidates": 1}}'])
            
            res_mappings, cached = map_concepts_to_proposed_tags(
                llm=client,
                candidates=candidates,
                current_tags=["activity/swimming"],
                user_text="I like swimming",
                assistant_text="",
                case_dir=Path(temp_dir),
                no_cache=True,
                provider_errors=[]
            )
            
            self.assertEqual(len(res_mappings), 1)
            self.assertEqual(res_mappings[0]["candidate_id"], "u1")
            self.assertFalse(cached)
        finally:
            shutil.rmtree(temp_dir)
