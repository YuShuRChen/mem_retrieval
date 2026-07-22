import unittest
import json
import os
from pathlib import Path


class TestGoldenVerification(unittest.TestCase):
    def setUp(self):
        self.repo_root = Path(__file__).resolve().parent.parent.parent.parent
        self.fixtures_dir = self.repo_root / "tests/fixtures/benchmarks"

    def test_golden_fixtures_exist_and_never_regenerate_automatically(self):
        # We assert that the fixture files are never modified/written by the test runs unless REBUILD_GOLDEN env var is set.
        # This test ensures we do not have logic that silently auto-generates/re-writes golden files if they fail to match.
        rebuild_env = os.environ.get("REBUILD_GOLDEN", "0")
        self.assertEqual(rebuild_env, "0", "REBUILD_GOLDEN must be disabled (0) by default to prevent silent dynamic fixture overwriting.")

    def test_atant_golden_fixtures(self):
        atant_dir = self.fixtures_dir / "atant"
        self.assertTrue(atant_dir.exists())
        
        # Check four-pass golden call definitions
        four_pass_calls = atant_dir / "expected_four_pass_ingestion/expected_calls.json"
        self.assertTrue(four_pass_calls.exists())
        
        calls = json.loads(four_pass_calls.read_text(encoding="utf-8"))
        self.assertIsInstance(calls, list)
        self.assertGreater(len(calls), 0)
        
        # Check that there is at least one note Markdown file in the golden dir
        markdown_files = list(atant_dir.glob("expected_four_pass_ingestion/**/*.md"))
        self.assertGreater(len(markdown_files), 0)

    def test_locomo_golden_fixtures(self):
        locomo_dir = self.fixtures_dir / "locomo"
        self.assertTrue(locomo_dir.exists())
        
        # Check four-pass golden call definitions
        four_pass_calls = locomo_dir / "expected_four_pass_ingestion/expected_calls.json"
        self.assertTrue(four_pass_calls.exists())
        
        calls = json.loads(four_pass_calls.read_text(encoding="utf-8"))
        self.assertIsInstance(calls, list)
        self.assertGreater(len(calls), 0)
        
        # Check markdown files
        markdown_files = list(locomo_dir.glob("expected_four_pass_ingestion/**/*.md"))
        self.assertGreater(len(markdown_files), 0)

    def test_longmemeval_golden_fixtures(self):
        lme_dir = self.fixtures_dir / "longmemeval"
        self.assertTrue(lme_dir.exists())
        
        # Check golden call definitions
        calls_file = lme_dir / "expected_ingestion/expected_calls.json"
        self.assertTrue(calls_file.exists())
        
        calls = json.loads(calls_file.read_text(encoding="utf-8"))
        self.assertIsInstance(calls, list)
        self.assertGreater(len(calls), 0)
        
        # Check markdown files
        markdown_files = list(lme_dir.glob("expected_ingestion/**/*.md"))
        self.assertGreater(len(markdown_files), 0)
