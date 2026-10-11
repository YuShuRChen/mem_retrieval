import unittest
import json
from pathlib import Path
from typing import Optional
from unittest.mock import patch

from src.methods.tag_graph.ingestion.stage_runner import IngestionStageRunner
from src.methods.tag_graph.ingestion.circuit_breaker import StructuralFailureTracker, FatalRunError
from src.ingestion.errors import CooperativeCancellationError
from src.methods.tag_graph.ingestion.errors import (
    IngestionResponseError,
    StructuralResponseError,
)
from src.methods.tag_graph.ingestion.validation import (
    validate_concept_response_generator,
    validate_mapping_response_generator,
)
from src.methods.tag_graph.ingestion.prompts import format_mapping_repair_prompt
from src.llm.errors import LLMAuthenticationError, LLMResponseParseError, LLMRateLimitError
from tests.methods.tag_graph.ingestion.test_helpers import ScriptedLLMClient
from src.llm.base import LLMResponse

class FakeCache:
    def __init__(self):
        self.store = {}
        self.deleted = set()
        self.updated = {}

    def path_for(self, prompt: str) -> Path:
        return Path(f"/fake/dir/{prompt}.json")

    def get(self, prompt: str):
        return self.store.get(prompt)

    def put(self, prompt: str, *, text: str, date, prompt_tokens, completion_tokens):
        from src.methods.tag_graph.ingestion.cache import CachedLLMResponse
        resp = CachedLLMResponse(
            text=text,
            date=date,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens
        )
        self.store[prompt] = resp
        return self.path_for(prompt)

    def update_text(self, prompt: str, text: str):
        if prompt in self.store:
            self.store[prompt].text = text
            self.updated[prompt] = text

    def delete(self, prompt: str):
        self.store.pop(prompt, None)
        self.deleted.add(prompt)


class FakeArtifactWriter:
    def __init__(self, fail_write=False):
        self.failures = []
        self.fail_write = fail_write

    def save_failed_response(self, *, cache_path: Path, attempt: int, text: str):
        if self.fail_write:
            raise IOError("Disk Full")
        self.failures.append((cache_path, attempt, text))
        return cache_path.with_name(f"{cache_path.name}.failed-{attempt}-123.txt")


class TestStageRunner(unittest.TestCase):
    def setUp(self):
        self.cache = FakeCache()
        self.artifact_writer = FakeArtifactWriter()
        self.tracker = StructuralFailureTracker(failure_limit=3)
        self.logs = []
        self.log_fn = lambda msg: self.logs.append(msg)

    def test_live_first_attempt_success(self):
        client = ScriptedLLMClient(['{"concepts": []}'])
        runner = IngestionStageRunner(
            llm=client,
            cache=self.cache,
            artifact_writer=self.artifact_writer,
            structural_failure_tracker=self.tracker,
            log_fn=self.log_fn,
            provider_attempts=3,
            validation_attempts=3
        )
        
        called_validation_soft = []
        def val(data, soft=False):
            called_validation_soft.append(soft)

        result = runner.run(
            stage="concepts",
            prompt="test",
            expected_keys="concepts",
            validator=val
        )
        
        self.assertEqual(result.text, '{"concepts": []}')
        self.assertEqual(result.parsed, {"concepts": []})
        self.assertFalse(result.cached)
        self.assertEqual(client.call_count, 1)
        self.assertEqual(called_validation_soft, [False])
        self.assertEqual(self.tracker.count("concepts"), 0)
        self.assertIn("test", self.cache.store)

    def test_per_call_validation_attempt_override_keeps_retry_budgets_separate(self):
        client = ScriptedLLMClient(['{"concepts": null}'])
        runner = IngestionStageRunner(
            llm=client,
            cache=self.cache,
            artifact_writer=self.artifact_writer,
            structural_failure_tracker=self.tracker,
            log_fn=self.log_fn,
            provider_attempts=3,
            validation_attempts=3,
            sleep_fn=lambda _seconds: None,
        )

        def validator(data, soft=False):
            if not isinstance(data.get("concepts"), list):
                raise StructuralResponseError("concepts must be a list")

        with self.assertRaises(StructuralResponseError):
            runner.run(
                stage="concepts",
                prompt="single semantic attempt",
                expected_keys="concepts",
                validator=validator,
                validation_attempts_override=1,
            )

        self.assertEqual(client.call_count, 1)

    def test_output_token_limit_is_a_model_validation_failure(self):
        client = ScriptedLLMClient([
            LLMResponse(
                prompt="test",
                text='{"concepts": []}',
                date="2026-07-21",
                extra_info={
                    "choices": [{"finish_reason": "length"}],
                },
            ),
            '{"concepts": []}',
        ])
        runner = IngestionStageRunner(
            llm=client,
            cache=self.cache,
            artifact_writer=self.artifact_writer,
            structural_failure_tracker=self.tracker,
            log_fn=self.log_fn,
            provider_attempts=1,
            validation_attempts=2,
            sleep_fn=lambda _seconds: None,
        )

        result = runner.run(
            stage="concepts",
            prompt="output-limit",
            expected_keys="concepts",
            validator=None,
        )

        self.assertEqual(client.call_count, 2)
        self.assertEqual(result.parsed, {"concepts": []})
        self.assertEqual(len(self.artifact_writer.failures), 1)

    def test_output_token_limit_error_is_marked_for_stage_specific_recovery(self):
        client = ScriptedLLMClient([
            LLMResponse(
                prompt="test",
                text='{"concepts": []}',
                date="2026-07-21",
                extra_info={"choices": [{"finish_reason": "length"}]},
            ),
        ])
        runner = IngestionStageRunner(
            llm=client,
            cache=self.cache,
            artifact_writer=self.artifact_writer,
            structural_failure_tracker=self.tracker,
            log_fn=self.log_fn,
            provider_attempts=1,
            validation_attempts=1,
            sleep_fn=lambda _seconds: None,
        )

        with self.assertRaises(StructuralResponseError) as raised:
            runner.run(
                stage="concepts",
                prompt="output-limit-marker",
                expected_keys="concepts",
                validator=None,
            )

        self.assertTrue(raised.exception.output_token_limit_reached)
        self.assertEqual(raised.exception.raw_response, '{"concepts": []}')

    def test_compatibility_validator_salvages_minority_invalid_entry(self):
        client = ScriptedLLMClient([
            json.dumps({
                "concepts": [
                    {
                        "type": "fact",
                        "category": "what",
                        "content": "likes apples",
                        "evidence": "I like apples",
                    },
                    {
                        "type": "fact",
                        "category": "what",
                        "content": "likes grapes",
                        "evidence": "I like grapes",
                    },
                    {"type": "fact"},
                ]
            })
        ])
        runner = IngestionStageRunner(
            llm=client,
            cache=self.cache,
            artifact_writer=self.artifact_writer,
            structural_failure_tracker=self.tracker,
            log_fn=self.log_fn,
            provider_attempts=1,
            validation_attempts=3,
        )

        result = runner.run(
            stage="concepts",
            prompt="salvage",
            expected_keys="concepts",
            validator=validate_concept_response_generator(
                "I like apples and I like grapes",
                "",
                log_fn=self.log_fn,
            ),
        )

        self.assertEqual(client.call_count, 1)
        self.assertEqual(
            result.parsed["concepts"],
            [
                {
                    "type": "fact",
                    "category": "what",
                    "content": "likes apples",
                    "evidence": "I like apples",
                },
                {
                    "type": "fact",
                    "category": "what",
                    "content": "likes grapes",
                    "evidence": "I like grapes",
                },
            ],
        )

        self.assertEqual(self.artifact_writer.failures, [])

    def test_strict_stage_never_softens_final_validation_attempt(self):
        client = ScriptedLLMClient(['{"mappings": []}'] * 3)
        runner = IngestionStageRunner(
            llm=client,
            cache=self.cache,
            artifact_writer=self.artifact_writer,
            structural_failure_tracker=self.tracker,
            log_fn=self.log_fn,
            provider_attempts=1,
            validation_attempts=3,
            sleep_fn=lambda _seconds: None,
        )
        soft_values = []

        def validator(_data, soft=False):
            soft_values.append(soft)
            raise IngestionResponseError("incomplete candidate coverage")

        with self.assertRaises(IngestionResponseError):
            runner.run(
                stage="mappings",
                prompt="strict",
                expected_keys="mappings",
                validator=validator,
                soft_final_validation=False,
            )

        self.assertEqual(soft_values, [False, False, False])

    def test_valid_cache_hit(self):
        self.cache.put("test", text='{"concepts": []}', date="d", prompt_tokens=1, completion_tokens=2)
        client = ScriptedLLMClient([])
        runner = IngestionStageRunner(
            llm=client,
            cache=self.cache,
            artifact_writer=self.artifact_writer,
            structural_failure_tracker=self.tracker,
            log_fn=self.log_fn
        )
        
        called_validation_soft = []
        def val(data, soft=False):
            called_validation_soft.append(soft)

        result = runner.run(
            stage="concepts",
            prompt="test",
            expected_keys="concepts",
            validator=val
        )
        
        self.assertEqual(result.text, '{"concepts": []}')
        self.assertTrue(result.cached)
        self.assertEqual(client.call_count, 0)
        self.assertEqual(called_validation_soft, [False])

    def test_invalid_cache_json_triggers_regeneration(self):
        # Cache text is invalid json
        from src.methods.tag_graph.ingestion.cache import CachedLLMResponse
        self.cache.store["test"] = CachedLLMResponse("invalid json", "d", 1, 2)
        client = ScriptedLLMClient(['{"concepts": []}'])
        runner = IngestionStageRunner(
            llm=client,
            cache=self.cache,
            artifact_writer=self.artifact_writer,
            structural_failure_tracker=self.tracker,
            log_fn=self.log_fn
        )
        
        result = runner.run(
            stage="concepts",
            prompt="test",
            expected_keys="concepts",
            validator=None
        )
        
        self.assertFalse(result.cached)
        self.assertEqual(result.text, '{"concepts": []}')
        self.assertIn("test", self.cache.deleted)
        self.assertEqual(client.call_count, 1)

    def test_cached_response_missing_expected_key(self):
        self.cache.put("test", text='{"metadata": 1}', date="d", prompt_tokens=1, completion_tokens=2)
        client = ScriptedLLMClient(['{"concepts": []}'])
        runner = IngestionStageRunner(
            llm=client,
            cache=self.cache,
            artifact_writer=self.artifact_writer,
            structural_failure_tracker=self.tracker,
            log_fn=self.log_fn
        )
        
        result = runner.run(
            stage="concepts",
            prompt="test",
            expected_keys="concepts",
            validator=None
        )
        
        self.assertFalse(result.cached)
        self.assertIn("test", self.cache.deleted)

    @patch("time.sleep", return_value=None)
    def test_cached_structural_failure_triggers_regeneration(self, mock_sleep):
        self.cache.put("test", text='{"concepts": []}', date="d", prompt_tokens=1, completion_tokens=2)
        client = ScriptedLLMClient(['{"concepts": []}'] * 4)
        runner = IngestionStageRunner(
            llm=client,
            cache=self.cache,
            artifact_writer=self.artifact_writer,
            structural_failure_tracker=self.tracker,
            log_fn=self.log_fn,
            validation_attempts=3
        )
        
        def val(data, soft=False):
            raise StructuralResponseError("Semantic error")

        with self.assertRaises(IngestionResponseError):
            runner.run(
                stage="concepts",
                prompt="test",
                expected_keys="concepts",
                validator=val
            )
        
        self.assertFalse(self.cache.get("test"))

    @patch("time.sleep", return_value=None)
    def test_structural_failure_then_success(self, mock_sleep):
        client = ScriptedLLMClient([
            '{"wrong_key": []}',
            '{"concepts": []}'
        ])
        runner = IngestionStageRunner(
            llm=client,
            cache=self.cache,
            artifact_writer=self.artifact_writer,
            structural_failure_tracker=self.tracker,
            log_fn=self.log_fn
        )
        
        result = runner.run(
            stage="concepts",
            prompt="test",
            expected_keys="concepts",
            validator=None
        )
        
        self.assertEqual(result.text, '{"concepts": []}')
        self.assertEqual(client.call_count, 2)
        # Verify scaling parameters updated
        last_call_kwargs = client.calls[-1]["kwargs"]
        self.assertEqual(last_call_kwargs.get("temperature"), 0.3)
        self.assertEqual(last_call_kwargs.get("max_tokens"), 8192)
        # Verify artifact recorded
        self.assertEqual(len(self.artifact_writer.failures), 1)
        self.assertEqual(self.tracker.count("concepts"), 0)

    def test_validation_retry_temperature_step_can_be_disabled(self):
        client = ScriptedLLMClient([
            '{"wrong_key": []}',
            '{"wrong_key": []}',
            '{"concepts": []}'
        ])
        runner = IngestionStageRunner(
            llm=client,
            cache=self.cache,
            artifact_writer=self.artifact_writer,
            structural_failure_tracker=self.tracker,
            log_fn=self.log_fn,
            validation_attempts=3,
        )

        result = runner.run(
            stage="concepts",
            prompt="test",
            expected_keys="concepts",
            validator=None,
            initial_temperature=0.0,
            validation_retry_temperature_step=0.0,
        )

        self.assertEqual(result.text, '{"concepts": []}')
        self.assertEqual(client.call_count, 3)
        # A zero retry step must keep every attempt at the initial temperature,
        # unlike the default escalating policy exercised above.
        for call in client.calls:
            self.assertEqual(call["kwargs"].get("temperature"), 0.0)

    def test_repair_prompt_builder_feeds_validation_error_without_changing_cache_identity(self):
        def flaky_validator(parsed, soft=False):
            if parsed.get("concepts") != ["ok"]:
                raise StructuralResponseError("invented value 'bad' is not an allowed concept")

        client = ScriptedLLMClient([
            '{"concepts": ["bad"]}',
            '{"concepts": ["ok"]}',
        ])
        runner = IngestionStageRunner(
            llm=client,
            cache=self.cache,
            artifact_writer=self.artifact_writer,
            structural_failure_tracker=self.tracker,
            log_fn=self.log_fn,
        )

        def repair_prompt_builder(base_prompt, error):
            return f"{base_prompt}\n\nThe previous response was rejected.\nError: {error}\nTry again."

        result = runner.run(
            stage="concepts",
            prompt="base-prompt",
            expected_keys="concepts",
            validator=flaky_validator,
            repair_prompt_builder=repair_prompt_builder,
        )

        self.assertEqual(result.text, '{"concepts": ["ok"]}')
        self.assertEqual(client.call_count, 2)

        # The first attempt uses the unmodified base prompt.
        self.assertEqual(client.calls[0]["prompt"], "base-prompt")
        # The retry carries the exact validation error as repair feedback.
        self.assertIn("invented value 'bad' is not an allowed concept", client.calls[1]["prompt"])
        self.assertNotEqual(client.calls[1]["prompt"], "base-prompt")

        # The successful result is cached under the original base prompt, not the repair prompt.
        self.assertIn("base-prompt", self.cache.store)
        self.assertEqual(self.cache.store["base-prompt"].text, '{"concepts": ["ok"]}')
        self.assertNotIn(client.calls[1]["prompt"], self.cache.store)

    def test_mapping_reserved_preference_prefix_failure_is_not_cached_and_corrected_retry_is(self):
        # Real Pass 3 mapping validator, not a fake: a bare "preference/" tag
        # with a single-component remainder must be rejected, the invalid
        # attempt must never be cached, and a corrected retry (with the
        # reserved prefix stripped down to a complete semantic path) must
        # succeed and be the thing that gets cached.
        candidates = [
            {"id": "u1", "type": "preference", "category": "what", "content": "likes running"}
        ]
        client = ScriptedLLMClient([
            '{"mappings": [{"candidate_id": "u1", "category": "what", "tag": "preference/running"}]}',
            '{"mappings": [{"candidate_id": "u1", "category": "what", "tag": "activity/running"}]}',
        ])
        runner = IngestionStageRunner(
            llm=client,
            cache=self.cache,
            artifact_writer=self.artifact_writer,
            structural_failure_tracker=self.tracker,
            log_fn=self.log_fn,
        )

        result = runner.run(
            stage="mappings",
            prompt="base-mapping-prompt",
            expected_keys="mappings",
            validator=validate_mapping_response_generator(candidates),
            repair_prompt_builder=lambda base_prompt, error: format_mapping_repair_prompt(
                base_prompt=base_prompt, error=error
            ),
        )

        self.assertEqual(client.call_count, 2)
        # The retry carries the exact repair guidance, naming the candidate.
        self.assertIn(
            "Candidate u1 used the reserved preference/ prefix",
            client.calls[1]["prompt"],
        )
        self.assertNotEqual(client.calls[1]["prompt"], "base-mapping-prompt")

        # Only the corrected, valid response is cached, under the original
        # (non-repair) prompt identity.
        self.assertIn("base-mapping-prompt", self.cache.store)
        cached_tag = json.loads(self.cache.store["base-mapping-prompt"].text)["mappings"][0]["tag"]
        self.assertEqual(cached_tag, "activity/running")
        self.assertNotIn(client.calls[1]["prompt"], self.cache.store)

        result_tag = json.loads(result.text)["mappings"][0]["tag"]
        self.assertEqual(result_tag, "activity/running")

    def test_mapping_cached_malformed_preference_response_is_deleted_and_regenerated(self):
        # A cached response that predates this fix (or was cached before an
        # unrelated invalidation) may still hold the malformed single-
        # component recovery. On a cache hit, re-validating it must fail,
        # delete the stale cache entry, and fall through to live generation
        # exactly like a fresh validation failure would.
        candidates = [
            {"id": "u1", "type": "preference", "category": "what", "content": "likes running"}
        ]
        stale_cached_text = json.dumps({
            "mappings": [{
                "candidate_id": "u1",
                "category": "what",
                "tag": "running",
                "normalization": {
                    "original_tag": "preference/running",
                    "reserved_preference_prefix_recovered": True,
                    "canonical_root_rewritten": False,
                },
            }]
        })
        self.cache.put(
            "base-mapping-prompt",
            text=stale_cached_text,
            date="2026-01-01",
            prompt_tokens=1,
            completion_tokens=1,
        )
        self.assertIn("base-mapping-prompt", self.cache.store)

        client = ScriptedLLMClient([
            '{"mappings": [{"candidate_id": "u1", "category": "what", "tag": "activity/running"}]}',
        ])
        runner = IngestionStageRunner(
            llm=client,
            cache=self.cache,
            artifact_writer=self.artifact_writer,
            structural_failure_tracker=self.tracker,
            log_fn=self.log_fn,
        )

        result = runner.run(
            stage="mappings",
            prompt="base-mapping-prompt",
            expected_keys="mappings",
            validator=validate_mapping_response_generator(candidates),
        )

        self.assertFalse(result.cached)
        self.assertEqual(client.call_count, 1)
        self.assertIn("base-mapping-prompt", self.cache.deleted)
        result_tag = json.loads(result.text)["mappings"][0]["tag"]
        self.assertEqual(result_tag, "activity/running")
        # The regenerated, valid response replaces the stale cache entry.
        self.assertEqual(
            json.loads(self.cache.store["base-mapping-prompt"].text)["mappings"][0]["tag"],
            "activity/running",
        )

    def test_truncated_json_retry_doubles_small_output_allowance(self):
        client = ScriptedLLMClient([
            '{"mappings": [',
            '{"mappings": []}',
        ])
        runner = IngestionStageRunner(
            llm=client,
            cache=self.cache,
            artifact_writer=self.artifact_writer,
            structural_failure_tracker=self.tracker,
            log_fn=self.log_fn,
            provider_attempts=1,
            validation_attempts=2,
            sleep_fn=lambda _seconds: None,
        )

        result = runner.run(
            stage="mappings",
            prompt="mapping-batch",
            expected_keys="mappings",
            validator=None,
            max_tokens=1024,
        )

        self.assertEqual(result.parsed, {"mappings": []})
        self.assertEqual(
            client.calls[0]["kwargs"]["max_tokens"],
            1024,
        )
        self.assertEqual(
            client.calls[1]["kwargs"]["max_tokens"],
            2048,
        )

    def test_exhausted_invalid_json_is_structural(self):
        client = ScriptedLLMClient(["not json"] * 3)
        runner = IngestionStageRunner(
            llm=client,
            cache=self.cache,
            artifact_writer=self.artifact_writer,
            structural_failure_tracker=self.tracker,
            log_fn=self.log_fn,
            provider_attempts=1,
            validation_attempts=3,
            sleep_fn=lambda _seconds: None,
        )

        with self.assertRaises(IngestionResponseError) as raised:
            runner.run(
                stage="mappings",
                prompt="invalid-json",
                expected_keys="mappings",
                validator=None,
            )

        self.assertIsInstance(raised.exception.__cause__, LLMResponseParseError)
        self.assertEqual(self.tracker.count("mappings"), 1)

    @patch("time.sleep", return_value=None)
    def test_three_exhausted_structural_attempts(self, mock_sleep):
        client = ScriptedLLMClient(['{"wrong_key": []}'] * 4)
        runner = IngestionStageRunner(
            llm=client,
            cache=self.cache,
            artifact_writer=self.artifact_writer,
            structural_failure_tracker=self.tracker,
            log_fn=self.log_fn,
            validation_attempts=3
        )
        
        with self.assertRaises(IngestionResponseError):
            runner.run(
                stage="concepts",
                prompt="test",
                expected_keys="concepts",
                validator=None
            )
            
        self.assertEqual(client.call_count, 3)
        self.assertEqual(len(self.artifact_writer.failures), 3)
        self.assertEqual(self.tracker.count("concepts"), 1)

    @patch("time.sleep", return_value=None)
    def test_structural_threshold_trip(self, mock_sleep):
        tracker = StructuralFailureTracker(failure_limit=1)
        client = ScriptedLLMClient(['{"wrong_key": []}'] * 3)
        runner = IngestionStageRunner(
            llm=client,
            cache=self.cache,
            artifact_writer=self.artifact_writer,
            structural_failure_tracker=tracker,
            log_fn=self.log_fn,
            validation_attempts=1
        )
        
        with self.assertRaises(FatalRunError):
            runner.run(
                stage="concepts",
                prompt="test",
                expected_keys="concepts",
                validator=None
            )
            
        self.assertTrue(tracker.is_fatal)
        self.assertEqual(tracker.count("concepts"), 1)

    @patch("time.sleep", return_value=None)
    def test_semantic_validation_failure_then_success(self, mock_sleep):
        client = ScriptedLLMClient([
            '{"concepts": []}',
            '{"concepts": []}'
        ])
        runner = IngestionStageRunner(
            llm=client,
            cache=self.cache,
            artifact_writer=self.artifact_writer,
            structural_failure_tracker=self.tracker,
            log_fn=self.log_fn
        )
        
        called_validation_soft = []
        def val(data, soft=False):
            called_validation_soft.append(soft)
            if len(called_validation_soft) == 1:
                raise StructuralResponseError("Semantic error")

        result = runner.run(
            stage="concepts",
            prompt="test",
            expected_keys="concepts",
            validator=val
        )
        
        self.assertEqual(result.text, '{"concepts": []}')
        self.assertEqual(client.call_count, 2)
        self.assertEqual(called_validation_soft, [False, False])
        self.assertEqual(self.tracker.count("concepts"), 0)

    @patch("time.sleep", return_value=None)
    def test_exhausted_semantic_failures(self, mock_sleep):
        client = ScriptedLLMClient(['{"concepts": []}'] * 4)
        runner = IngestionStageRunner(
            llm=client,
            cache=self.cache,
            artifact_writer=self.artifact_writer,
            structural_failure_tracker=self.tracker,
            log_fn=self.log_fn,
            validation_attempts=3
        )
        
        def val(data, soft=False):
            raise StructuralResponseError("Semantic error")

        with self.assertRaises(IngestionResponseError):
            runner.run(
                stage="concepts",
                prompt="test",
                expected_keys="concepts",
                validator=val
            )
            
        self.assertEqual(self.tracker.count("concepts"), 1)

    def test_provider_configuration_value_error_is_not_structural(self):
        client = ScriptedLLMClient(
            [ValueError("configuration error: model missing")]
        )
        runner = IngestionStageRunner(
            llm=client,
            cache=self.cache,
            artifact_writer=self.artifact_writer,
            structural_failure_tracker=self.tracker,
            log_fn=self.log_fn,
            provider_attempts=3,
            validation_attempts=3,
        )

        with self.assertRaisesRegex(
            ValueError,
            "configuration error: model missing",
        ):
            runner.run(
                stage="concepts",
                prompt="test",
                expected_keys="concepts",
                validator=None,
            )

        self.assertEqual(client.call_count, 1)
        self.assertEqual(self.tracker.count("concepts"), 0)

    def test_validator_programming_value_error_is_not_structural(self):
        client = ScriptedLLMClient(['{"concepts": []}'])
        runner = IngestionStageRunner(
            llm=client,
            cache=self.cache,
            artifact_writer=self.artifact_writer,
            structural_failure_tracker=self.tracker,
            log_fn=self.log_fn,
        )

        def validator(_data, soft=False):
            raise ValueError("validator configuration error")

        with self.assertRaisesRegex(
            ValueError,
            "validator configuration error",
        ):
            runner.run(
                stage="concepts",
                prompt="test",
                expected_keys="concepts",
                validator=validator,
            )

        self.assertEqual(client.call_count, 1)
        self.assertEqual(self.tracker.count("concepts"), 0)

    @patch("time.sleep", return_value=None)
    def test_provider_transient_failure_then_success(self, mock_sleep):
        client = ScriptedLLMClient([
            LLMRateLimitError("Rate limit"),
            '{"concepts": []}'
        ])
        runner = IngestionStageRunner(
            llm=client,
            cache=self.cache,
            artifact_writer=self.artifact_writer,
            structural_failure_tracker=self.tracker,
            log_fn=self.log_fn,
            provider_attempts=3
        )
        
        result = runner.run(
            stage="concepts",
            prompt="test",
            expected_keys="concepts",
            validator=None
        )
        
        self.assertEqual(result.text, '{"concepts": []}')
        self.assertEqual(self.tracker.count("concepts"), 0)

    def test_provider_retry_exhaustion(self):
        client = ScriptedLLMClient([LLMRateLimitError("Rate limit")] * 8)
        runner = IngestionStageRunner(
            llm=client,
            cache=self.cache,
            artifact_writer=self.artifact_writer,
            structural_failure_tracker=self.tracker,
            log_fn=self.log_fn,
            provider_attempts=3
        )
        
        with self.assertRaises(LLMRateLimitError):
            runner.run(
                stage="concepts",
                prompt="test",
                expected_keys="concepts",
                validator=None
            )
            
        self.assertEqual(self.tracker.count("concepts"), 0)

    def test_authentication_error(self):
        client = ScriptedLLMClient([LLMAuthenticationError("Invalid API key")])
        runner = IngestionStageRunner(
            llm=client,
            cache=self.cache,
            artifact_writer=self.artifact_writer,
            structural_failure_tracker=self.tracker,
            log_fn=self.log_fn
        )
        
        with self.assertRaises(FatalRunError):
            runner.run(
                stage="concepts",
                prompt="test",
                expected_keys="concepts",
                validator=None
            )
            
        self.assertTrue(self.tracker.is_fatal)

    def test_fatal_tracker_already_set(self):
        self.tracker.fatal_event.set()
        client = ScriptedLLMClient(['{"concepts": []}'])
        runner = IngestionStageRunner(
            llm=client,
            cache=self.cache,
            artifact_writer=self.artifact_writer,
            structural_failure_tracker=self.tracker,
            log_fn=self.log_fn
        )
        
        with self.assertRaises(CooperativeCancellationError):
            runner.run(
                stage="concepts",
                prompt="test",
                expected_keys="concepts",
                validator=None
            )

    @patch("time.sleep", return_value=None)
    def test_artifact_write_failure(self, mock_sleep):
        self.artifact_writer.fail_write = True
        client = ScriptedLLMClient([
            '{"wrong_key": []}',
            '{"concepts": []}'
        ])
        runner = IngestionStageRunner(
            llm=client,
            cache=self.cache,
            artifact_writer=self.artifact_writer,
            structural_failure_tracker=self.tracker,
            log_fn=self.log_fn
        )
        
        result = runner.run(
            stage="concepts",
            prompt="test",
            expected_keys="concepts",
            validator=None
        )
        
        self.assertEqual(result.text, '{"concepts": []}')
        self.assertTrue(any("[WARNING] Failed to write raw failure response" in l for l in self.logs))

    def test_logger_context_prefix(self):
        client2 = ScriptedLLMClient([
            LLMRateLimitError("Transient rate limit"),
            '{"concepts": []}'
        ])
        runner2 = IngestionStageRunner(
            llm=client2,
            cache=self.cache,
            artifact_writer=self.artifact_writer,
            structural_failure_tracker=self.tracker,
            log_fn=self.log_fn
        )
        runner2.run(
            stage="concepts",
            prompt="test",
            expected_keys="concepts",
            validator=None,
            context_log="worker-1"
        )
        
        self.assertTrue(any(
            "[worker-1] [LLM REQUEST ERROR]" in line
            for line in self.logs
        ))

    def test_logs_every_provider_attempt_start_and_outcome(self):
        client = ScriptedLLMClient([
            LLMRateLimitError("Transient rate limit"),
            '{"concepts": []}',
        ])
        runner = IngestionStageRunner(
            llm=client,
            cache=self.cache,
            artifact_writer=self.artifact_writer,
            structural_failure_tracker=self.tracker,
            log_fn=self.log_fn,
            provider_attempts=3,
            validation_attempts=3,
            sleep_fn=lambda _seconds: None,
        )

        runner.run(
            stage="concepts",
            request_label="pass_1_user_concepts",
            prompt="test prompt",
            expected_keys="concepts",
            validator=None,
            context_log="Case c1 Turn s1:t1",
        )

        starts = [
            line for line in self.logs
            if "[LLM REQUEST START]" in line
        ]
        errors = [
            line for line in self.logs
            if "[LLM REQUEST ERROR]" in line
        ]
        results = [
            line for line in self.logs
            if "[LLM REQUEST RESULT]" in line
        ]
        self.assertEqual(len(starts), 2)
        self.assertEqual(len(errors), 1)
        self.assertEqual(len(results), 1)
        self.assertIn("provider_attempt=1/3", starts[0])
        self.assertIn("provider_attempt=2/3", starts[1])
        self.assertIn("request_id=", starts[0])
        self.assertIn("request=pass_1_user_concepts", errors[0])
        self.assertIn("request_id=", errors[0])
        self.assertIn("outcome=error", errors[0])
        self.assertIn("retrying=true", errors[0])
        self.assertIn("elapsed_seconds=", errors[0])
        self.assertIn("request=pass_1_user_concepts", results[0])
        self.assertIn("request_id=", results[0])
        self.assertIn("outcome=success", results[0])
        self.assertIn("input_tokens=10", results[0])
        self.assertIn("output_tokens=10", results[0])
        self.assertIn("response_chars=16", results[0])

    def test_logs_final_provider_error_without_retry(self):
        client = ScriptedLLMClient([
            LLMRateLimitError("final rate limit"),
        ])
        runner = IngestionStageRunner(
            llm=client,
            cache=self.cache,
            artifact_writer=self.artifact_writer,
            structural_failure_tracker=self.tracker,
            log_fn=self.log_fn,
            provider_attempts=1,
        )

        with self.assertRaises(LLMRateLimitError):
            runner.run(
                stage="concepts",
                request_label="pass_2_assistant_concepts",
                prompt="test",
                expected_keys="concepts",
                validator=None,
            )

        starts = [
            line for line in self.logs
            if "[LLM REQUEST START]" in line
        ]
        errors = [
            line for line in self.logs
            if "[LLM REQUEST ERROR]" in line
        ]
        self.assertEqual(len(starts), 1)
        self.assertEqual(len(errors), 1)
        self.assertIn("provider_attempt=1/1", errors[0])
        self.assertIn("request_id=", errors[0])
        self.assertIn("retrying=false", errors[0])
        self.assertNotIn("retry_wait_seconds=", errors[0])

    def test_reports_provider_and_validation_attempt_progress(self):
        events = []
        client = ScriptedLLMClient([
            LLMRateLimitError("Transient rate limit"),
            '{"wrong_key": []}',
            '{"concepts": []}',
        ])
        runner = IngestionStageRunner(
            llm=client,
            cache=self.cache,
            artifact_writer=self.artifact_writer,
            structural_failure_tracker=self.tracker,
            log_fn=self.log_fn,
            provider_attempts=3,
            validation_attempts=3,
            sleep_fn=lambda _seconds: None,
            progress_callback=lambda *event: events.append(event),
        )

        runner.run(
            stage="concepts",
            prompt="test",
            expected_keys="concepts",
            validator=None,
        )

        self.assertEqual(events, [
            ("concepts", "provider_attempt", 1, 3),
            ("concepts", "provider_attempt", 2, 3),
            ("concepts", "validation_attempt", 2, 3),
            ("concepts", "provider_attempt", 1, 3),
        ])

    def test_stage_isolation(self):
        client = ScriptedLLMClient(['{"concepts": []}'])
        runner = IngestionStageRunner(
            llm=client,
            cache=self.cache,
            artifact_writer=self.artifact_writer,
            structural_failure_tracker=self.tracker,
            log_fn=self.log_fn
        )
        
        self.tracker.record_structural_failure("mappings")
        runner.run(
            stage="concepts",
            prompt="test",
            expected_keys="concepts",
            validator=None
        )
        
        self.assertEqual(self.tracker.count("mappings"), 1)
        self.assertEqual(self.tracker.count("concepts"), 0)
