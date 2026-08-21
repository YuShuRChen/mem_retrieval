import unittest
import ast
import tempfile
import shutil
import json
from pathlib import Path

from src.evaluations.benchmarking.capabilities import get_benchmark_capabilities
from src.evaluations.benchmarking.evaluation_profiles import get_evaluation_profile
from src.evaluations.atant_runtime import validate_and_write_manifest


class TestAtantLegacyIsolation(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.repo_root = Path(__file__).resolve().parent.parent.parent.parent

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    def test_import_isolation(self):
        # Verify that no shared ingestion components import atant_legacy_runtime
        src_dir = self.repo_root / "src"
        forbidden_dirs = [
            src_dir / "methods/tag_graph/ingestion",
            src_dir / "evaluations/benchmarking",
            src_dir / "evaluations/benchmarks",
        ]
        for fd in forbidden_dirs:
            for p in fd.glob("**/*.py"):
                content = p.read_text(encoding="utf-8")
                if "atant_legacy_runtime" in content:
                    self.fail(f"Forbidden reference to atant_legacy_runtime in shared component: {p.relative_to(src_dir)}")

    def test_default_mode_is_four_pass(self):
        caps = get_benchmark_capabilities("atant")
        self.assertEqual(caps.default_ingestion_mode, "four-pass")

    def test_manifest_differences(self):
        # Manifest schema differs/tracks ingestion_mode
        manifest_path_4p = self.temp_dir / "ingestion_manifest.json"
        validate_and_write_manifest(
            case_dir=self.temp_dir,
            case_id="story_1",
            ingestion_mode="four-pass",
            prompt_hashes={"mapping": "h1"},
            resume=False,
            model_context_limit=65536,
            model_output_limit=32768,
        )
        self.assertTrue(manifest_path_4p.exists())
        data_4p = json.loads(manifest_path_4p.read_text(encoding="utf-8"))
        self.assertEqual(data_4p["ingestion_mode"], "four-pass")

    def test_resume_incompatible_rejection(self):
        # Populate legacy manifest and verify four-pass resume fails
        case_dir = self.temp_dir / "story_1"
        case_dir.mkdir()
        
        # Write legacy note to simulate legacy output
        (case_dir / "note.md").write_text("Hello", encoding="utf-8")
        manifest_path = case_dir / "ingestion_manifest.json"
        manifest_path.write_text(json.dumps({"ingestion_mode": "legacy"}), encoding="utf-8")

        with self.assertRaises(ValueError) as ctx:
            validate_and_write_manifest(
                case_dir=case_dir,
                case_id="story_1",
                ingestion_mode="four-pass",
                prompt_hashes={"mapping": "h1"},
                resume=True,
                model_context_limit=65536,
                model_output_limit=32768,
            )
        self.assertIn("Resume rejected", str(ctx.exception))
