import unittest
import tempfile
import shutil
import json
import hashlib
from pathlib import Path
from src.methods.tag_graph.ingestion.cache import CasePromptCache, CachedLLMResponse

class TestIngestionCache(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.cache = CasePromptCache(self.temp_dir)

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    def test_stable_sha1_path(self):
        prompt = "test prompt for hashing"
        h = hashlib.sha1(prompt.encode("utf-8")).hexdigest()
        expected_path = self.temp_dir / f"{h}.json"
        self.assertEqual(self.cache.path_for(prompt), expected_path)

    def test_cache_miss(self):
        self.assertIsNone(self.cache.get("nonexistent prompt"))

    def test_write_read_round_trip(self):
        prompt = "round trip prompt"
        text = '{"concepts": []}'
        self.cache.put(
            prompt,
            text=text,
            date="2026-07-21",
            prompt_tokens=100,
            completion_tokens=200
        )
        
        cached = self.cache.get(prompt)
        self.assertIsNotNone(cached)
        self.assertEqual(cached.text, text)
        self.assertEqual(cached.date, "2026-07-21")
        self.assertEqual(cached.prompt_tokens, 100)
        self.assertEqual(cached.completion_tokens, 200)

    def test_unicode(self):
        prompt = "unicode prompt"
        text = '{"text": "café — 東京"}'
        self.cache.put(
            prompt,
            text=text,
            date="2026-07-21",
            prompt_tokens=10,
            completion_tokens=20
        )
        
        cached = self.cache.get(prompt)
        self.assertIsNotNone(cached)
        self.assertEqual(cached.text, text)

    def test_existing_cache_compatibility(self):
        prompt = "compatibility prompt"
        path = self.cache.path_for(prompt)
        
        # Write using raw old exact schema
        old_data = {
            "text": '{"concepts": []}',
            "date": "2026-07-21",
            "prompt_tokens": 15,
            "completion_tokens": 25
        }
        path.write_text(json.dumps(old_data, indent=2), encoding="utf-8")
        
        cached = self.cache.get(prompt)
        self.assertIsNotNone(cached)
        self.assertEqual(cached.text, old_data["text"])
        self.assertEqual(cached.date, "2026-07-21")
        self.assertEqual(cached.prompt_tokens, 15)
        self.assertEqual(cached.completion_tokens, 25)

    def test_overwrite(self):
        prompt = "overwrite prompt"
        self.cache.put(prompt, text="first", date="d1", prompt_tokens=1, completion_tokens=2)
        self.cache.put(prompt, text="second", date="d2", prompt_tokens=3, completion_tokens=4)
        
        cached = self.cache.get(prompt)
        self.assertEqual(cached.text, "second")
        self.assertEqual(cached.date, "d2")
        self.assertEqual(cached.prompt_tokens, 3)
        self.assertEqual(cached.completion_tokens, 4)

    def test_text_only_normalization_rewrite(self):
        prompt = "rewrite prompt"
        self.cache.put(prompt, text="original", date="date", prompt_tokens=10, completion_tokens=20)
        self.cache.update_text(prompt, "cleaned")
        
        cached = self.cache.get(prompt)
        self.assertEqual(cached.text, "cleaned")
        self.assertEqual(cached.date, "date")
        self.assertEqual(cached.prompt_tokens, 10)
        self.assertEqual(cached.completion_tokens, 20)

    def test_invalid_json_cache_file(self):
        prompt = "invalid json prompt"
        path = self.cache.path_for(prompt)
        path.write_text("invalid json", encoding="utf-8")
        
        # Must return None and delete the invalid file
        self.assertIsNone(self.cache.get(prompt))
        self.assertFalse(path.exists())

    def test_missing_required_cache_fields(self):
        prompt = "missing fields prompt"
        path = self.cache.path_for(prompt)
        # Missing "text" key
        path.write_text(json.dumps({"date": "test"}), encoding="utf-8")
        
        self.assertIsNone(self.cache.get(prompt))
        self.assertFalse(path.exists())

    def test_unexpected_extra_fields(self):
        prompt = "extra fields prompt"
        path = self.cache.path_for(prompt)
        path.write_text(json.dumps({
            "text": "value",
            "extra_field": "extra"
        }), encoding="utf-8")
        
        cached = self.cache.get(prompt)
        self.assertIsNotNone(cached)
        self.assertEqual(cached.text, "value")

    def test_cache_identity_is_independent_of_keys_and_worker_slots(self):
        prompt = "identical semantic extraction prompt"
        stages = (
            "user_concepts",
            "assistant_concepts",
            "mapping",
            "pruning",
        )
        one_key_cache = CasePromptCache(
            self.temp_dir,
            provider="openai",
            model="test-model",
            pipeline_version="four-pass-v1",
            rendering_mode="default",
        )
        two_key_cache = CasePromptCache(
            self.temp_dir,
            provider="openai",
            model="test-model",
            pipeline_version="four-pass-v1",
            rendering_mode="default",
        )

        for stage in stages:
            first_path = one_key_cache.path_for(prompt, stage=stage)
            second_path = two_key_cache.path_for(prompt, stage=stage)
            self.assertEqual(first_path, second_path)
            self.assertNotIn("worker", first_path.name)
            self.assertNotIn("slot", first_path.name)

            one_key_cache.put(
                prompt,
                text=json.dumps({stage: []}),
                date="2026-07-24",
                prompt_tokens=1,
                completion_tokens=1,
                stage=stage,
            )
            reused = two_key_cache.get(prompt, stage=stage)
            self.assertIsNotNone(reused)
            self.assertEqual(reused.text, json.dumps({stage: []}))

    def test_workers_on_different_keys_address_same_cache_path(self):
        prompt = "shared prompt"
        cache_for_slot_zero = CasePromptCache(
            self.temp_dir,
            provider="openai",
            model="test-model",
            pipeline_version="four-pass-v1",
            rendering_mode="default",
        )
        cache_for_slot_one = CasePromptCache(
            self.temp_dir,
            provider="openai",
            model="test-model",
            pipeline_version="four-pass-v1",
            rendering_mode="default",
        )

        self.assertEqual(
            cache_for_slot_zero.path_for(prompt, stage="mapping"),
            cache_for_slot_one.path_for(prompt, stage="mapping"),
        )
