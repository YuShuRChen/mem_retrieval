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
        from src.methods.tag_graph.ingestion.errors import (
            StructuralResponseError,
        )

        def validator(data, soft=False):
            if len(data.get("concepts", [])) == 0 and not soft:
                raise StructuralResponseError("List cannot be empty")

        client = ScriptedLLMClient([
            '{"concepts": []}',  # fails first structural validation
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

    def test_success_does_not_reset_run_failure_count(self):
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
        self.assertEqual(consecutive_structural_failures["concepts"], 5)

    def test_circuit_breaker_fatal_threshold(self):
        # The eighth exhausted structural failure triggers the run threshold.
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

        # The eighth run-scoped structural failure triggers the circuit breaker.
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


class TestWrapperNoCache(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.cache_dir = self.temp_dir

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    def test_extract_user_concepts_no_cache(self):
        from src.evaluations.longmemeval_to_taggraph import extract_user_concepts
        from src.evaluations.ingestion.cache import CasePromptCache
        from src.methods.tag_graph.ingestion.prompts import format_user_concept_prompt

        # Pre-populate cache
        prompt = format_user_concept_prompt("hello", "")
        cache = CasePromptCache(self.cache_dir)
        cache.put(
            prompt,
            text='{"concepts": [{"id": "u1", "type": "fact", "content": "cached_fact", "evidence": "hello"}]}',
            date="2026-07-21",
            prompt_tokens=10,
            completion_tokens=10
        )

        # 1. Call with no_cache=True.
        # It should NOT read cache, should make a client call, and return cached=False.
        client1 = ScriptedLLMClient(['{"concepts": [{"id": "u1", "type": "fact", "category": "what", "content": "new_fact", "evidence": "hello"}]}'])
        res1, cached1 = extract_user_concepts(
            llm=client1,
            user_text="hello",
            history_context="",
            case_dir=self.cache_dir,
            no_cache=True,
            provider_errors=[]
        )
        self.assertFalse(cached1)
        self.assertEqual(res1[0]["content"], "new_fact")
        self.assertEqual(client1.call_count, 1)

        # Verify that the cache file on disk has NOT been overwritten (still holds cached_fact)
        disk_val1 = cache.get(prompt)
        self.assertIn("cached_fact", disk_val1.text)

        # 2. Call with refresh_cache=True.
        # It should ignore the cache, make a client call, return cached=False, and overwrite the cache file.
        client2 = ScriptedLLMClient(['{"concepts": [{"id": "u1", "type": "fact", "category": "what", "content": "refreshed_fact", "evidence": "hello"}]}'])
        res2, cached2 = extract_user_concepts(
            llm=client2,
            user_text="hello",
            history_context="",
            case_dir=self.cache_dir,
            no_cache=False,
            refresh_cache=True,
            provider_errors=[]
        )
        self.assertFalse(cached2)
        self.assertEqual(res2[0]["content"], "refreshed_fact")
        self.assertEqual(client2.call_count, 1)

        # Verify that the cache file on disk has indeed been overwritten with the refreshed_fact
        disk_val2 = cache.get(prompt)
        self.assertIn("refreshed_fact", disk_val2.text)

    def test_extract_assistant_concepts_no_cache(self):
        from src.evaluations.longmemeval_to_taggraph import extract_assistant_concepts
        from src.evaluations.ingestion.cache import CasePromptCache
        from src.methods.tag_graph.ingestion.prompts import format_assistant_concept_prompt

        prompt = format_assistant_concept_prompt("user_hi", "assistant_hello")
        cache = CasePromptCache(self.cache_dir)
        cache.put(
            prompt,
            text='{"concepts": [{"id": "a1", "type": "fact", "content": "cached_fact", "evidence": "assistant_hello"}]}',
            date="2026-07-21",
            prompt_tokens=10,
            completion_tokens=10
        )

        client = ScriptedLLMClient(['{"concepts": [{"id": "a1", "type": "fact", "category": "what", "content": "new_fact", "evidence": "assistant_hello"}]}'])
        res, cached = extract_assistant_concepts(
            llm=client,
            user_text="user_hi",
            assistant_text="assistant_hello",
            case_dir=self.cache_dir,
            no_cache=True,
            provider_errors=[]
        )
        self.assertFalse(cached)
        self.assertEqual(res[0]["content"], "new_fact")
        self.assertEqual(client.call_count, 1)

        # Verify cache remains untouched
        disk_val = cache.get(prompt)
        self.assertIn("cached_fact", disk_val.text)

    def test_map_concepts_to_proposed_tags_no_cache(self):
        from src.evaluations.longmemeval_to_taggraph import map_concepts_to_proposed_tags
        from src.evaluations.ingestion.cache import CasePromptCache
        from src.methods.tag_graph.prompts import format_concept_mapping_prompt

        candidates = [{"id": "u1", "type": "fact", "category": "what", "content": "swimming", "evidence": "I like swimming"}]

        prompt = format_concept_mapping_prompt(candidates, ["activity/swimming"], "I like swimming", "")
        cache = CasePromptCache(self.cache_dir)
        cache.put(
            prompt,
            text='{"mappings": [{"candidate_id": "u1", "category": "what", "tag": "activity/swimming"}]}',
            date="2026-07-21",
            prompt_tokens=10,
            completion_tokens=10
        )

        client = ScriptedLLMClient(['{"mappings": [{"candidate_id": "u1", "tag": "activity/new_swimming"}]}'])
        res, cached = map_concepts_to_proposed_tags(
            llm=client,
            candidates=candidates,
            current_tags=["activity/swimming"],
            user_text="I like swimming",
            assistant_text="",
            case_dir=self.cache_dir,
            no_cache=True,
            provider_errors=[]
        )
        self.assertFalse(cached)
        self.assertEqual(res[0]["tag"], "activity/new_swimming")
        self.assertEqual(client.call_count, 1)

        # Verify cache remains untouched
        disk_val = cache.get(prompt)
        self.assertIn("activity/swimming", disk_val.text)
        self.assertNotIn("activity/new_swimming", disk_val.text)

    def test_prune_and_canonicalize_tags_no_cache(self):
        from src.evaluations.longmemeval_to_taggraph import prune_and_canonicalize_tags
        from src.evaluations.ingestion.cache import CasePromptCache
        from src.methods.tag_graph.ingestion.prompts import format_group_resolution_prompt
        from src.methods.tag_graph.ingestion.tag_grouping import build_tag_resolution_groups

        proposed_mappings = [{"candidate_id": "u1", "candidate_content": "swimming", "candidate_type": "fact", "category": "what", "tag": "activity/swimming"}]
        groups = build_tag_resolution_groups(proposed_mappings=proposed_mappings, current_tags=["activity/swimming_pool"])
        prompt = format_group_resolution_prompt(group=groups[0], proposed_mappings=proposed_mappings)
        cache = CasePromptCache(self.cache_dir)
        cache.put(
            prompt,
            text='{"resolutions": [{"tag": "activity/swimming", "candidate_ids": ["u1"], "decision": "retain_proposed", "reason": "swimming activity distinction"}]}',
            date="2026-07-21",
            prompt_tokens=10,
            completion_tokens=10
        )

        client = ScriptedLLMClient(
            [
                '{"resolutions": [{"tag": "activity/swimming_pool", "candidate_ids": ["u1"], "decision": "reuse_existing", "reason": "swimming activity concept matches swimming pool"}]}'
            ]
        )
        res, cached = prune_and_canonicalize_tags(
            llm=client,
            proposed_mappings=proposed_mappings,
            current_tags=["activity/swimming_pool"],
            case_dir=self.cache_dir,
            no_cache=True,
            provider_errors=[]
        )
        self.assertFalse(cached)
        self.assertEqual(res["what"], ["activity/swimming_pool"])
        self.assertEqual(client.call_count, 1)

        # Verify cache remains untouched
        disk_val = cache.get(prompt)
        cached_res = json.loads(disk_val.text)["resolutions"][0]
        self.assertEqual(cached_res["tag"], "activity/swimming")
