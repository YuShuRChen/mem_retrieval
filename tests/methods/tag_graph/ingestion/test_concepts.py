import unittest
import json
import tempfile
import shutil
from pathlib import Path
from typing import Optional, List
from src.methods.tag_graph.ingestion.concepts import (
    ASSISTANT_CONCEPT_MAX_TOKENS,
    add_candidate_ids,
    validate_concepts,
    extract_user_concepts,
    extract_assistant_concepts,
    ConceptStageResult
)
from src.methods.tag_graph.ingestion.stage_runner import IngestionStageRunner, StageRunResult
from src.methods.tag_graph.ingestion.circuit_breaker import StructuralFailureTracker
from src.methods.tag_graph.ingestion.extraction_contracts import ExtractionStatus

class FakeRunner:
    def __init__(self, text: str, cached: bool = False, is_fatal: bool = False):
        self.text = text
        self.cached = cached
        self.is_fatal = is_fatal
        self.calls = []
        self.validation_attempts = 3
        self.cache = FakeCache()

    def run(self, **kwargs) -> StageRunResult:
        self.calls.append(kwargs)
        if self.is_fatal:
            from src.methods.tag_graph.ingestion.circuit_breaker import FatalRunError
            raise FatalRunError("Fatal")
        parsed = json.loads(self.text)
        validator = kwargs.get("validator")
        if validator is not None:
            validator(parsed, soft=False)
        return StageRunResult(
            text=json.dumps(parsed),
            parsed=parsed,
            cached=self.cached,
        )


class FakeCache:
    def __init__(self):
        self.values = {}

    def path_for(self, prompt: str) -> Path:
        return Path(f"/fake/cache/{prompt}")

    def put(self, prompt, *, text, date, prompt_tokens, completion_tokens):
        self.values[prompt] = text
        return self.path_for(prompt)


class TestConcepts(unittest.TestCase):
    def test_empty_user_source_skips_pass_one_without_provider_call(self):
        runner = FakeRunner('{"concepts": []}')
        result = extract_user_concepts(
            runner=runner, user_text="", history_context=""
        )
        self.assertEqual(result.concepts, [])
        self.assertIs(result.extraction_status, ExtractionStatus.SUCCESS_EMPTY)
        self.assertEqual(runner.calls, [])

    def test_candidate_id_generation(self):
        # Empty list
        self.assertEqual(add_candidate_ids([], "u"), [])
        
        # One concept
        c1 = {"type": "fact", "content": "one", "evidence": "ev1"}
        res = add_candidate_ids([c1], "u")
        self.assertEqual(res, [{"id": "u1", "type": "fact", "content": "one", "evidence": "ev1"}])
        
        # Several concepts
        c2 = {"type": "preference", "content": "two", "evidence": "ev2"}
        res2 = add_candidate_ids([c1, c2], "a")
        self.assertEqual(res2[0]["id"], "a1")
        self.assertEqual(res2[1]["id"], "a2")
        
        # Check original dictionary not mutated
        self.assertNotIn("id", c1)

    def test_user_concept_success(self):
        runner = FakeRunner('{"concepts": [{"type": "fact", "category": "what", "content": "hello", "evidence": "hello"}]}')
        
        res = extract_user_concepts(
            runner=runner,
            user_text="hello",
            history_context="yesterday",
            cache_dir=Path("/dummy")
        )
        
        self.assertEqual(len(res.concepts), 1)
        self.assertEqual(res.concepts[0]["id"], "u1")
        self.assertEqual(res.concepts[0]["content"], "hello")
        self.assertFalse(res.cached)
        self.assertIs(res.extraction_status, ExtractionStatus.SUCCESS)
        self.assertEqual(res.diagnostics.hard_invalid_count, 0)
        
        # Verify run kwargs
        self.assertEqual(runner.calls[0]["stage"], "concepts")
        self.assertEqual(
            runner.calls[0]["request_label"],
            "pass_1_user_concepts",
        )
        self.assertEqual(runner.calls[0]["expected_keys"], "concepts")

    def test_assistant_concept_success(self):
        runner = FakeRunner('{"concepts": [{"type": "fact", "category": "what", "content": "world", "evidence": "world"}]}')
        
        res = extract_assistant_concepts(
            runner=runner,
            user_text="hello",
            assistant_text="world",
            cache_dir=Path("/dummy")
        )
        
        self.assertEqual(len(res.concepts), 1)
        self.assertEqual(res.concepts[0]["id"], "a1")
        self.assertEqual(res.concepts[0]["content"], "world")
        self.assertEqual(
            runner.calls[0]["request_label"],
            "pass_2_assistant_concepts",
        )
        self.assertEqual(
            runner.calls[0]["max_tokens"],
            ASSISTANT_CONCEPT_MAX_TOKENS,
        )

    def test_assistant_concepts_are_not_truncated(self):
        evidence = [f"item {index}" for index in range(15)]
        concepts = [
            {
                "type": "fact",
                "category": "what",
                "content": value,
                "evidence": value,
            }
            for value in evidence
        ]
        runner = FakeRunner(json.dumps({"concepts": concepts}))
        result = extract_assistant_concepts(
            runner=runner,
            user_text="List the items",
            assistant_text=" ".join(evidence),
        )

        self.assertEqual(len(result.concepts), len(evidence))
        self.assertEqual(
            [concept["content"] for concept in result.concepts],
            evidence,
        )

    def test_empty_assistant_shortcut(self):
        runner = FakeRunner('{"concepts": []}')
        res = extract_assistant_concepts(
            runner=runner,
            user_text="hello",
            assistant_text="",
            cache_dir=Path("/dummy")
        )
        
        self.assertEqual(res.concepts, [])
        self.assertTrue(res.cached)
        self.assertIs(
            res.extraction_status,
            ExtractionStatus.SUCCESS_EMPTY,
        )
        self.assertEqual(len(runner.calls), 0)

    def test_history_leak_stripped(self):
        # Current user says "I want water". History says "My dog is friendly".
        # Model returns concepts from history. They must be stripped by the validator!
        # Let's test the validator constructed for user concepts
        from src.methods.tag_graph.ingestion.validation import validate_concept_response_generator
        
        source = "I want water"
        history = "My dog is friendly"
        validator = validate_concept_response_generator(source, history)
        
        # Both concepts returned: one from current source, one leaked from history
        data = {
            "concepts": [
                {"type": "fact", "category": "what", "content": "wants water", "evidence": "I want water"},
                {"type": "fact", "category": "what", "content": "dog is friendly", "evidence": "dog is friendly"}
            ]
        }
        # In soft mode or normal mode, history leaks are stripped silently
        validator(data, soft=False)
        self.assertEqual(len(data["concepts"]), 1)
        self.assertEqual(data["concepts"][0]["evidence"], "I want water")

    def test_final_secondary_validation_rejection(self):
        # Test validate_concepts secondary validation
        concepts = [
            {"type": "fact", "category": "what", "content": "likes tea", "evidence": "I like tea"},
            {"type": "fact", "category": "what", "content": "likes coffee", "evidence": "I like coffee"} # Evidence is missing from source
        ]
        
        logs = []
        log_fn = lambda msg: logs.append(msg)
        
        validated = validate_concepts(
            concepts=concepts,
            source_text="I like tea",
            context_log="worker-1",
            log_fn=log_fn
        )

        
        self.assertEqual(len(validated), 1)
        self.assertEqual(validated[0]["content"], "likes tea")
        self.assertTrue(any("[EVIDENCE REJECTED]" in l for l in logs))
        self.assertTrue(any("worker-1" in l for l in logs))
