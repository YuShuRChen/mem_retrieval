import unittest
import tempfile
import shutil
from pathlib import Path

from src.evaluations.benchmarking.manifest import IngestionManifest, write_ingestion_manifest
from src.evaluations.benchmarking.provenance import (
    CorpusCompatibilityPolicy,
    resolve_corpus_provenance,
)


class TestProvenance(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    def _write_manifest(self, case_id: str, benchmark: str, mode: str, path: Path, rendering_mode: str = "default", model: str = "gpt-4", hashes: dict = None) -> None:
        case_dir = path / case_id
        case_dir.mkdir(parents=True, exist_ok=True)
        manifest = IngestionManifest(
            manifest_version=1,
            benchmark=benchmark,
            case_id=case_id,
            ingestion_mode=mode,
            rendering_mode=rendering_mode,
            input_modality="text",
            pipeline_version="four_pass_hierarchical_v1",
            prompt_hashes=hashes if hashes is not None else {},
            provider="openai",
            model=model
        )
        write_ingestion_manifest(manifest, case_dir / "ingestion_manifest.json")

    def test_homogeneous_corpus(self):
        self._write_manifest("case_1", "locomo", "four-pass", self.temp_dir, "speaker_caption")
        self._write_manifest("case_2", "locomo", "four-pass", self.temp_dir, "speaker_caption")
        
        prov = resolve_corpus_provenance(
            case_dirs=[self.temp_dir / "case_1", self.temp_dir / "case_2"],
            benchmark="locomo"
        )
        self.assertEqual(prov.benchmark, "locomo")
        self.assertEqual(prov.ingestion_mode, "four-pass")
        self.assertEqual(prov.rendering_mode, "speaker_caption")
        self.assertEqual(prov.source, "manifest")

    def test_benchmark_mismatch_rejection(self):
        self._write_manifest("case_1", "atant", "four-pass", self.temp_dir)
        with self.assertRaises(ValueError) as ctx:
            resolve_corpus_provenance(
                case_dirs=[self.temp_dir / "case_1"],
                benchmark="locomo"
            )
        self.assertIn("does not match selected benchmark", str(ctx.exception))

    def test_mixed_rendering_modes_rejection(self):
        self._write_manifest("case_1", "locomo", "four-pass", self.temp_dir, "speaker_caption")
        self._write_manifest("case_2", "locomo", "four-pass", self.temp_dir, "speaker_text")
        
        with self.assertRaises(ValueError) as ctx:
            resolve_corpus_provenance(
                case_dirs=[self.temp_dir / "case_1", self.temp_dir / "case_2"],
                benchmark="locomo",
                policy=CorpusCompatibilityPolicy(require_same_rendering_mode=True)
            )
        self.assertIn("Mixed rendering modes detected", str(ctx.exception))

    def test_mixed_rendering_modes_allowed_by_policy(self):
        self._write_manifest("case_1", "locomo", "four-pass", self.temp_dir, "speaker_caption")
        self._write_manifest("case_2", "locomo", "four-pass", self.temp_dir, "speaker_text")
        
        prov = resolve_corpus_provenance(
            case_dirs=[self.temp_dir / "case_1", self.temp_dir / "case_2"],
            benchmark="locomo",
            policy=CorpusCompatibilityPolicy(require_same_rendering_mode=False)
        )
        # Resolved rendering mode will fall back to default benchmark mode ("speaker_caption") when mixed
        self.assertEqual(prov.rendering_mode, "speaker_caption")

    def test_legacy_fallback_resolution(self):
        # Empty case directory with no manifest
        case_dir = self.temp_dir / "case_empty"
        case_dir.mkdir()
        
        prov = resolve_corpus_provenance(
            case_dirs=[case_dir],
            benchmark="atant"
        )
        self.assertEqual(prov.ingestion_mode, "legacy")
        self.assertEqual(prov.source, "legacy_fallback")

    def test_explicit_override_conflicts(self):
        self._write_manifest("case_1", "locomo", "four-pass", self.temp_dir, "speaker_caption")
        with self.assertRaises(ValueError) as ctx:
            resolve_corpus_provenance(
                case_dirs=[self.temp_dir / "case_1"],
                benchmark="locomo",
                explicit_ingestion_mode="legacy"
            )
        self.assertIn("conflicts with manifest mode", str(ctx.exception))

    def test_partial_manifest_coverage(self):
        self._write_manifest("case_1", "locomo", "four-pass", self.temp_dir, "speaker_caption")
        case2 = self.temp_dir / "case_2"
        case2.mkdir(exist_ok=True)
        with self.assertRaises(ValueError) as ctx:
            resolve_corpus_provenance(
                case_dirs=[self.temp_dir / "case_1", case2],
                benchmark="locomo"
            )
        self.assertIn("Partial manifest coverage detected", str(ctx.exception))

    def test_mixed_prompt_hashes(self):
        self._write_manifest("case_1", "locomo", "four-pass", self.temp_dir, "speaker_caption", hashes={"stage1": "h1"})
        self._write_manifest("case_2", "locomo", "four-pass", self.temp_dir, "speaker_caption", hashes={"stage1": "h2"})
        with self.assertRaises(ValueError) as ctx:
            resolve_corpus_provenance(
                case_dirs=[self.temp_dir / "case_1", self.temp_dir / "case_2"],
                benchmark="locomo"
            )
        self.assertIn("Mixed prompt hashes detected", str(ctx.exception))

    def test_unknown_fallback_resolution(self):
        case_empty = self.temp_dir / "case_empty"
        case_empty.mkdir(exist_ok=True)
        prov = resolve_corpus_provenance(
            case_dirs=[case_empty],
            benchmark="longmemeval"
        )
        self.assertEqual(prov.ingestion_mode, "unknown")
        self.assertEqual(prov.source, "unknown")
