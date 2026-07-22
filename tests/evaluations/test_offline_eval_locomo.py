import unittest
import tempfile
import shutil
import csv
import subprocess
import sys
from pathlib import Path


class TestOfflineEvalLocomo(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.repo_root = Path(__file__).resolve().parent.parent.parent
        self.dataset_path = self.repo_root / "tests/fixtures/benchmarks/locomo/minimal.json"
        
        # Create a pre-extracted dir inside temp_dir
        self.preextracted_dir = self.temp_dir / "preextracted"
        self.preextracted_dir.mkdir()
        
        # LoCoMo case ID is "conv-30" which resolves to case name "000_conv-30"
        self.case_dir = self.preextracted_dir / "000_conv-30"
        self.case_dir.mkdir()
        
        # Create dummy notes
        (self.case_dir / "2023-01-20-001-hey-jon.md").write_text("Hey Jon! Good to see you.", encoding="utf-8")
        (self.case_dir / "2023-01-20-002-job.md").write_text("I lost my job as a banker on 19 January.", encoding="utf-8")
        (self.case_dir / "2023-01-20-003-gina.md").write_text("Gina spoke.", encoding="utf-8")
        (self.case_dir / "2023-01-20-004-dancing.md").write_text("dancing.", encoding="utf-8")
        (self.case_dir / "2023-01-29-001-clothing-store.md").write_text("I just launched an ad campaign for my clothing store.", encoding="utf-8")

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    def test_locomo_evaluation_flow(self):
        output_csv = self.temp_dir / "locomo_eval.csv"
        
        cmd = [
            sys.executable,
            "src/evaluations/offline_eval.py",
            "--benchmark", "locomo",
            "--dataset", str(self.dataset_path),
            "--preextracted-dir", str(self.preextracted_dir),
            "--output", str(output_csv),
            "--llm", "dummy",
            "--method", "tag_graph",
            "--k", "3"
        ]

        # Run offline evaluation via subprocess
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)

        # Verify summary console output
        self.assertIn("OFFLINE EVALUATION SUMMARY", res.stdout)
        
        # Verify CSV output
        self.assertTrue(output_csv.exists())
        with open(output_csv, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)

        # There are 2 queries in minimal.json
        self.assertEqual(len(rows), 2)
        for r in rows:
            self.assertIn(r["question_id"], {"conv-30_q1", "conv-30_q2"})
            self.assertEqual(r["recall_at_1"], "0.0") # Since tag_graph search dummy doesn't find them, metrics should resolve
