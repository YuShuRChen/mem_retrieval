import unittest
import json
import tempfile
import shutil
from pathlib import Path

from src.evaluations.benchmarking.manifest import (
    IngestionManifest,
    read_ingestion_manifest,
    write_ingestion_manifest,
    upgrade_legacy_manifest,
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
