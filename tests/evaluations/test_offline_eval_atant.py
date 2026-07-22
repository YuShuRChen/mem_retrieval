import unittest
import tempfile
import shutil
import csv
import subprocess
import sys
from pathlib import Path


class TestOfflineEvalAtant(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.repo_root = Path(__file__).resolve().parent.parent.parent
        self.dataset_path = self.repo_root / "tests/fixtures/benchmarks/atant/minimal.jsonl"
        
        # Paths for legacy and four pass
        self.legacy_preextracted = self.repo_root / "tests/fixtures/benchmarks/atant/expected_ingestion"
        self.four_pass_preextracted = self.repo_root / "tests/fixtures/benchmarks/atant/expected_four_pass_ingestion"

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    def test_atant_legacy_evaluation(self):
        output_csv = self.temp_dir / "atant_legacy_eval.csv"
        
        cmd = [
            sys.executable,
            "src/evaluations/offline_eval.py",
            "--benchmark", "atant",
            "--dataset", str(self.dataset_path),
            "--preextracted-dir", str(self.repo_root / "tests/fixtures/benchmarks/atant/expected_ingestion"),
            "--output", str(output_csv),
            "--llm", "dummy",
            "--limit", "2"
        ]

        # Run offline evaluation via subprocess
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)

        self.assertIn("Recall@1:        N/A", res.stdout)
        self.assertIn("Recall@3:        N/A", res.stdout)
        self.assertIn("Recall@5:        N/A", res.stdout)
        
        # Verify CSV output
        self.assertTrue(output_csv.exists())
        with open(output_csv, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)

        self.assertEqual(len(rows), 3) # 2 questions from story 1, 1 question from story 2
        for r in rows:
            self.assertEqual(r["recall_at_1"], "") # Recall is None, serialized as empty
            self.assertIn(r["question_id"], {"1_q1", "1_q2", "2_q1"})

    def test_atant_four_pass_evaluation(self):
        output_csv = self.temp_dir / "atant_four_pass_eval.csv"
        
        cmd = [
            sys.executable,
            "src/evaluations/offline_eval.py",
            "--benchmark", "atant",
            "--dataset", str(self.dataset_path),
            "--preextracted-dir", str(self.repo_root / "tests/fixtures/benchmarks/atant/expected_four_pass_ingestion"),
            "--output", str(output_csv),
            "--llm", "dummy",
            "--limit", "2"
        ]

        # Run offline evaluation via subprocess
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)

        self.assertIn("Recall@1:        N/A", res.stdout)
        
        # Verify CSV output
        self.assertTrue(output_csv.exists())
        with open(output_csv, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)

        self.assertEqual(len(rows), 3)
