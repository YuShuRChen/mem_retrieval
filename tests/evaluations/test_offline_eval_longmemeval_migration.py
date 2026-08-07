import unittest
import tempfile
import shutil
import csv
import subprocess
import sys
from pathlib import Path

from src.evaluations.benchmarks.longmemeval import LongMemEvalAdapter
from src.evaluations.benchmarking.evaluation_profiles import get_profile


class TestOfflineEvalLongMemEvalMigration(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.repo_root = Path(__file__).resolve().parent.parent.parent
        self.dataset_path = self.repo_root / "tests/fixtures/benchmarks/longmemeval/minimal.json"
        self.preextracted_dir = self.repo_root / "tests/fixtures/benchmarks/longmemeval/expected_ingestion"

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    def test_longmemeval_migration_golden_parity(self):
        output_csv = self.temp_dir / "eval_out.csv"
        
        cmd = [
            sys.executable,
            "src/evaluations/offline_eval.py",
            "--dataset", str(self.dataset_path),
            "--preextracted-dir", str(self.preextracted_dir),
            "--output", str(output_csv),
            "--llm", "dummy",
            "--benchmark", "longmemeval"
        ]

        # Run offline evaluation via subprocess
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)

        # 1. Assert exactly the same console output summaries
        self.assertIn("Recall@1:        0.5000", res.stdout)
        self.assertIn("Recall@3:        1.0000", res.stdout)
        self.assertIn("Recall@5:        1.0000", res.stdout)
        self.assertIn("MRR:             1.0000", res.stdout)
        self.assertIn("Answer F1:       0.0000", res.stdout)
        self.assertIn("Exact Match:     0.0000", res.stdout)

        # 2. Verify CSV columns and rows parity
        self.assertTrue(output_csv.exists())
        with open(output_csv, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)

        self.assertEqual(len(rows), 2)
        
        # Row 1 check
        self.assertEqual(rows[0]["question_id"], "case-lme-001")
        self.assertEqual(rows[0]["question_category"], "multi-session")
        self.assertEqual(rows[0]["recall_at_1"], "0.5")
        self.assertEqual(rows[0]["mrr"], "1.0")
        self.assertEqual(rows[0]["file_1"], "2026-07-21-003-destination-121898.md")
        self.assertEqual(rows[0]["session_1"], "session-b")
        
        # Row 2 check
        self.assertEqual(rows[1]["question_id"], "case-lme-002")
        self.assertEqual(rows[1]["question_category"], "single-session")
        self.assertEqual(rows[1]["recall_at_1"], "0.5")
        self.assertEqual(rows[1]["mrr"], "1.0")
        self.assertEqual(rows[1]["file_1"], "2026-07-24-001-purchase-976927.md")
        self.assertEqual(rows[1]["session_1"], "session-e")
