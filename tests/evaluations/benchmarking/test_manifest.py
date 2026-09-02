import unittest
import json
import tempfile
import shutil
from pathlib import Path

from src.methods.tag_graph.ingestion.manifest import (
    compute_config_fingerprint,
    IngestionManifest,
    read_ingestion_manifest,
    write_ingestion_manifest,
    upgrade_legacy_manifest,
    validate_manifest_for_resume,
)


class TestManifest(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    def test_manifest_round_trip(self):
        manifest = IngestionManifest(
            manifest_version=1,
            benchmark="locomo",
            case_id="conv-30",
            ingestion_mode="four-pass",
            rendering_mode="speaker_caption",
            input_modality="caption-augmented-text",
            pipeline_version="four_pass_hierarchical_v1",
            prompt_hashes={"user": "h1", "mapping": "h2", "pruning": "h3"},
            provider="mock",
            model="mock-model"
        )
        path = self.temp_dir / "ingestion_manifest.json"
        write_ingestion_manifest(manifest, path)
        
        # Verify deterministic JSON ordering (keys are serialized in exact order of the schema mapping)
        content = path.read_text(encoding="utf-8")
        lines = [line.strip() for line in content.splitlines() if ":" in line]
        # "manifest_version" should be first
        self.assertTrue(lines[0].startswith('"manifest_version"'))
        
        read_manifest = read_ingestion_manifest(path)
        self.assertEqual(read_manifest, manifest)

    def test_upgrade_legacy_unversioned_manifest(self):
        raw = {
            "benchmark": "longmemeval",
            "case_id": "case_1",
            "ingestion_mode": "four-pass",
            "provider": "openai",
            "model": "gpt-4o"
        }
        manifest = upgrade_legacy_manifest(raw)
        self.assertEqual(manifest.manifest_version, 1)
        self.assertEqual(manifest.benchmark, "longmemeval")
        self.assertEqual(manifest.case_id, "case_1")
        self.assertEqual(manifest.input_modality, "text")
        self.assertEqual(manifest.pipeline_version, "unknown")
        self.assertEqual(manifest.prompt_hashes, {})
        self.assertIsNone(manifest.rendering_mode)

    def test_missing_required_fields_and_defaults(self):
        with self.assertRaises(ValueError):
            upgrade_legacy_manifest({})
        with self.assertRaises(ValueError):
            upgrade_legacy_manifest({"benchmark": "locomo"})

    def test_mixed_manifest_versions(self):
        raw_v2 = {
            "manifest_version": 2,
            "benchmark": "locomo",
            "case_id": "conv-30",
            "ingestion_mode": "four-pass"
        }
        manifest = upgrade_legacy_manifest(raw_v2)
        self.assertEqual(manifest.manifest_version, 2)

    def test_runtime_capacity_does_not_change_resume_fingerprint(self):
        semantic_config = {
            "benchmark": "longmemeval",
            "ingestion_mode": "four-pass",
            "provider": "openai",
            "model": "test-model",
            "rendering_mode": "default",
            "pipeline_version": "four-pass-v1",
            "note_identity_version": "reserved_slots_v1",
            "prompt_hashes": {
                "user": "u",
                "assistant": "a",
                "mapping": "m",
                "pruning": "p",
            },
        }
        one_key = {
            **semantic_config,
            "api_key_count": 1,
            "authentication_slot_count": 1,
            "workers_per_key": 8,
            "total_workers": 8,
        }
        two_keys = {
            **semantic_config,
            "api_key_count": 2,
            "authentication_slot_count": 2,
            "workers_per_key": 8,
            "total_workers": 16,
        }
        fingerprint_a = compute_config_fingerprint(one_key)
        fingerprint_b = compute_config_fingerprint(two_keys)
        self.assertEqual(fingerprint_a, fingerprint_b)

        existing = IngestionManifest(
            manifest_version=2,
            benchmark="longmemeval",
            case_id="case-1",
            ingestion_mode="four-pass",
            rendering_mode="default",
            input_modality="text",
            pipeline_version="four-pass-v1",
            prompt_hashes=semantic_config["prompt_hashes"],
            provider="openai",
            model="test-model",
            config_fingerprint=fingerprint_a,
            note_identity_version="reserved_slots_v1",
        )
        validate_manifest_for_resume(
            existing,
            expected_benchmark="longmemeval",
            expected_mode="four-pass",
            expected_case_id="case-1",
            expected_provider="openai",
            expected_model="test-model",
            expected_pipeline_version="four-pass-v1",
            expected_hashes=semantic_config["prompt_hashes"],
            expected_config_fingerprint=fingerprint_b,
            expected_note_identity_version="reserved_slots_v1",
        )

    def test_semantic_changes_still_reject_resume(self):
        existing = IngestionManifest(
            manifest_version=2,
            benchmark="locomo",
            case_id="case-1",
            ingestion_mode="four-pass",
            rendering_mode="speaker_caption",
            input_modality="caption-augmented-text",
            pipeline_version="four-pass-v1",
            prompt_hashes={"assistant": "original"},
            provider="openai",
            model="model-a",
            config_fingerprint="fingerprint-a",
        )

        with self.assertRaisesRegex(ValueError, "mismatching model"):
            validate_manifest_for_resume(
                existing,
                expected_benchmark="locomo",
                expected_mode="four-pass",
                expected_provider="openai",
                expected_model="model-b",
                expected_pipeline_version="four-pass-v1",
            )
        with self.assertRaisesRegex(ValueError, "prompt hashes"):
            validate_manifest_for_resume(
                existing,
                expected_benchmark="locomo",
                expected_mode="four-pass",
                expected_pipeline_version="four-pass-v1",
                expected_hashes={"assistant": "changed"},
            )
