import unittest
from pathlib import Path

class TestAtantFourPassMigration(unittest.TestCase):
    def setUp(self):
        self.repo_root = Path(__file__).resolve().parent.parent.parent.parent
        self.converter_path = self.repo_root / "src/evaluations/atant_to_taggraph.py"

    def test_wrapper_delegates_without_dataset_parsing(self):
        self.assertTrue(self.converter_path.exists())
        code = self.converter_path.read_text(encoding="utf-8")
        self.assertIn(
            "from src.evaluations.ingest_benchmark import main as ingest_main",
            code,
        )
        self.assertNotIn("AtantAdapter", code)
        self.assertNotIn("load_cases", code)
        self.assertNotIn("ingest_story_legacy", code)

    def test_legacy_mode_is_isolated(self):
        from src.evaluations.atant_legacy_runtime import ingest_story_legacy
        from src.evaluations.benchmark_bootstrap import register_builtin_benchmarks
        from src.evaluations.ingestion.spec_registry import get_ingestion_spec

        self.assertTrue(callable(ingest_story_legacy))
        register_builtin_benchmarks()
        self.assertIn("legacy", get_ingestion_spec("atant").runtimes_by_mode)

        code = self.converter_path.read_text(encoding="utf-8")
        self.assertIn("choices=[\"legacy\", \"four-pass\"]", code.replace("'", '"'))
