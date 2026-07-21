import unittest
import json
import tempfile
import time
import shutil
from pathlib import Path
from unittest.mock import patch, MagicMock
from src.llm.base import LLMResponse
from tests.methods.tag_graph.ingestion.test_helpers import ScriptedLLMClient
from src.evaluations.longmemeval_to_taggraph import (
    generate_with_retry_and_cache,
    fatal_run_event,
    consecutive_structural_failures,
    FatalRunError,
    StructuralResponseError,
    get_cache_path
)
from src.llm.errors import LLMRateLimitError

class TestRetryAndCircuitBreaker(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.cache_path = self.temp_dir / "test_prompt.json"
        
        # Reset globals
        fatal_run_event.clear()
        for k in consecutive_structural_failures:
            consecutive_structural_failures[k] = 0
            
        # Patch sleep to not block tests
        self.sleep_patcher = patch("time.sleep", return_value=None)
        self.mock_sleep = self.sleep_patcher.start()

    def tearDown(self):
        shutil.rmtree(self.temp_dir)
        self.sleep_patcher.stop()

    def test_first_attempt_success(self):
        client = ScriptedLLMClient(['{"concepts": []}'])
        out, cached = generate_with_retry_and_cache(
            llm=client,
            prompt="test",
            cache_path=self.cache_path,
            no_cache=True,
            provider_errors=[],
            expected_key="concepts"
        )
        self.assertEqual(out, '{"concepts": []}')
        self.assertFalse(cached)
        self.assertEqual(client.call_count, 1)

    def test_structural_failure_then_success(self):
        # A StructuralResponseError is raised by validators (e.g. invalid type/structure)
        def validator(data, soft=False):
            if "concepts" not in data or not isinstance(data["concepts"], list):
                raise StructuralResponseError("Concepts list is required")

        client = ScriptedLLMClient([
            '{"wrong_key": 1}', # triggers structural failure
            '{"concepts": []}'
        ])

        out, cached = generate_with_retry_and_cache(
            llm=client,
            prompt="test",
            cache_path=self.cache_path,
            no_cache=True,
            provider_errors=[],
            validator=validator,
            expected_key="concepts"
        )
        self.assertEqual(out, '{"concepts": []}')
        self.assertFalse(cached)
        self.assertEqual(client.call_count, 2)
        
        # Check raw failed response was saved
        failed_files = list(self.temp_dir.glob("*.failed-*"))
        self.assertEqual(len(failed_files), 1)
        self.assertIn("wrong_key", failed_files[0].read_text(encoding="utf-8"))

    def test_semantic_validation_failure_then_success(self):
        # Semantic validation failure is represented by raising ValueError/TypeError
        def validator(data, soft=False):
            if len(data.get("concepts", [])) == 0 and not soft:
                raise ValueError("List cannot be empty")

        client = ScriptedLLMClient([
            '{"concepts": []}', # fails first time (ValueError)
            '{"concepts": [{"type": "fact", "content": "x", "evidence": "y"}]}'
        ])

        out, cached = generate_with_retry_and_cache(
            llm=client,
            prompt="test",
            cache_path=self.cache_path,
            no_cache=True,
            provider_errors=[],
            validator=validator,
            expected_key="concepts"
        )
        self.assertFalse(cached)
        self.assertEqual(client.call_count, 2)

    def test_transient_provider_failure_then_success(self):
        class TransientError(Exception):
            pass

        client = ScriptedLLMClient([
            TransientError("Temporary rate limit or timeout"),
            '{"concepts": []}'
        ])

        out, cached = generate_with_retry_and_cache(
            llm=client,
            prompt="test",
            cache_path=self.cache_path,
            no_cache=True,
            provider_errors=[TransientError],
            expected_key="concepts"
        )
        self.assertEqual(out, '{"concepts": []}')
        self.assertFalse(cached)
        self.assertEqual(client.call_count, 2)

    def test_provider_retry_exhaustion(self):
        class RateLimitError(Exception):
            pass

        client = ScriptedLLMClient([RateLimitError("Rate limit exceeded")] * 8)

        with self.assertRaises(LLMRateLimitError):
            generate_with_retry_and_cache(
                llm=client,
                prompt="test",
                cache_path=self.cache_path,
                no_cache=True,
                provider_errors=[RateLimitError],
                expected_key="concepts"
            )

    def test_authentication_failure_stops_immediately(self):
        class AuthError(Exception):
            pass

        # Simulated exception with unauthorized error message text
        client = ScriptedLLMClient([AuthError("unauthorized: invalid API key")])

        with self.assertRaises(FatalRunError):
            generate_with_retry_and_cache(
                llm=client,
                prompt="test",
                cache_path=self.cache_path,
                no_cache=True,
                provider_errors=[AuthError],
                expected_key="concepts"
            )
        self.assertTrue(fatal_run_event.is_set())
        self.assertEqual(client.call_count, 1)

    def test_local_validation_error_with_401_not_treated_as_auth_failure(self):
        def validator(data, soft=False):
            # A local error that happens to have "401" or similar in it
            raise ValueError("Invalid tag: finance/401(k) planning")

        client = ScriptedLLMClient(['{"concepts": []}'] * 3)

        with self.assertRaises(ValueError):
            generate_with_retry_and_cache(
                llm=client,
                prompt="test",
                cache_path=self.cache_path,
                no_cache=True,
                provider_errors=[],
                validator=validator,
                expected_key="concepts"
            )
        
        # Must NOT set fatal_run_event since it's a local validation error
        self.assertFalse(fatal_run_event.is_set())

    def test_counter_resets_on_success(self):
        consecutive_structural_failures["concepts"] = 5
        client = ScriptedLLMClient(['{"concepts": []}'])

        generate_with_retry_and_cache(
            llm=client,
            prompt="test",
            cache_path=self.cache_path,
            no_cache=True,
            provider_errors=[],
            expected_key="concepts"
        )
        self.assertEqual(consecutive_structural_failures["concepts"], 0)

    def test_circuit_breaker_fatal_threshold(self):
        # 8 consecutive structural failures throws circuit breaker FatalRunError
        def validator(data, soft=False):
            raise StructuralResponseError("Failed schema")

        # Program 30 failing runs
        client = ScriptedLLMClient(['{"concepts": []}'] * 30)

        for i in range(7):
            with self.assertRaises(StructuralResponseError):
                generate_with_retry_and_cache(
                    llm=client,
                    prompt=f"test_{i}",
                    cache_path=self.temp_dir / f"test_{i}.json",
                    no_cache=True,
                    provider_errors=[],
                    validator=validator,
                    expected_key="concepts"
                )
            self.assertFalse(fatal_run_event.is_set())
            self.assertEqual(consecutive_structural_failures["concepts"], i + 1)

        # The 8th consecutive structural failure must trigger the circuit breaker
        with self.assertRaises(FatalRunError):
            generate_with_retry_and_cache(
                llm=client,
                prompt="test_8",
                cache_path=self.temp_dir / "test_8.json",
                no_cache=True,
                provider_errors=[],
                validator=validator,
                expected_key="concepts"
            )
        self.assertTrue(fatal_run_event.is_set())


class TestCacheManagement(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.cache_path = get_cache_path("test_prompt", self.temp_dir)
        
        fatal_run_event.clear()
        for k in consecutive_structural_failures:
            consecutive_structural_failures[k] = 0

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    def test_cache_hits_and_metadata(self):
        # 1. First run, writes to cache (unicode content cafe/boisson)
        unicode_response = '{"concepts": [{"type": "fact", "content": "café", "evidence": "café"}]}'
        client = ScriptedLLMClient([unicode_response])

        out1, cached1 = generate_with_retry_and_cache(
            llm=client,
            prompt="test_prompt",
            cache_path=self.cache_path,
            no_cache=False,
            provider_errors=[],
            expected_key="concepts"
        )
        self.assertFalse(cached1)
        self.assertEqual(client.call_count, 1)

        # Verify cache file content
        cache_data = json.loads(self.cache_path.read_text(encoding="utf-8"))
        self.assertEqual(cache_data["prompt_tokens"], 10)
        self.assertEqual(cache_data["completion_tokens"], 10)
        self.assertEqual(cache_data["date"], "2026-07-21")
        self.assertIn("café", cache_data["text"])

        # 2. Second run, should hit cache and NOT trigger LLM call
        client_empty = ScriptedLLMClient([]) # Will raise error if generate is called
        out2, cached2 = generate_with_retry_and_cache(
            llm=client_empty,
            prompt="test_prompt",
            cache_path=self.cache_path,
            no_cache=False,
            provider_errors=[],
            expected_key="concepts"
        )
        self.assertTrue(cached2)
        self.assertEqual(out2, out1)

    def test_invalid_cache_file_deletion(self):
        # Malformed cache file on disk
        self.cache_path.write_text("invalid json content", encoding="utf-8")

        client = ScriptedLLMClient(['{"concepts": []}'])
        out, cached = generate_with_retry_and_cache(
            llm=client,
            prompt="test_prompt",
            cache_path=self.cache_path,
            no_cache=False,
            provider_errors=[],
            expected_key="concepts"
        )
        self.assertFalse(cached)
        self.assertEqual(client.call_count, 1)
        
        # Old invalid cache was removed and new one written
        self.assertTrue(self.cache_path.exists())
        self.assertIn("concepts", self.cache_path.read_text(encoding="utf-8"))
