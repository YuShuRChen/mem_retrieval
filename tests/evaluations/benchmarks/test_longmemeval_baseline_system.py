import unittest
import json
import tempfile
import io
import shutil
import hashlib
from pathlib import Path
from tools.longmemeval.raw_loader import load_dataset
from src.evaluations.longmemeval_to_taggraph import _process_one_case_impl
from tests.methods.tag_graph.ingestion.test_helpers import ScriptedLLMClient

class TestLongMemEvalBaselineSystem(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.base_out_dir = self.temp_dir / "out"
        self.repo_root = Path(__file__).resolve().parent.parent.parent.parent
        self.fixture_path = self.repo_root / "tests/fixtures/benchmarks/longmemeval/minimal.json"
        self.golden_dir = self.repo_root / "tests/fixtures/benchmarks/longmemeval/expected_ingestion"

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    def _get_mapped_filename(self, name: str) -> str:
        if name == "2026-07-21-002-model-d98a4c.md":
            return "2026-07-21-003-model-d98a4c.md"
        if name == "2026-07-21-003-destination-121898.md":
            return "2026-07-21-004-destination-121898.md"
        return name

    def test_longmemeval_baseline_system_golden(self):
        # Load expected calls
        with open(self.golden_dir / "expected_calls.json", "r", encoding="utf-8") as f:
            expected_calls = json.load(f)

        responses_c1 = [c["response"] for c in expected_calls if c["case"] == "case-lme-001"]
        responses_c2 = [c["response"] for c in expected_calls if c["case"] == "case-lme-002"]

        cases = load_dataset(self.fixture_path)

        # 1. Run Case 1 Ingestion
        client1 = ScriptedLLMClient(responses_c1)
        log_file1 = io.StringIO()
        metrics1 = _process_one_case_impl(
            case=cases[0],
            base_out_dir=self.base_out_dir,
            llm=client1,
            provider="mock",
            no_cache=False,
            verbose=False,
            log_file=log_file1
        )

        # 2. Run Case 2 Ingestion
        client2 = ScriptedLLMClient(responses_c2)
        log_file2 = io.StringIO()
        metrics2 = _process_one_case_impl(
            case=cases[1],
            base_out_dir=self.base_out_dir,
            llm=client2,
            provider="mock",
            no_cache=False,
            verbose=False,
            log_file=log_file2
        )

        # 3. Compare LLM Call Sequence & Prompt Hashes
        self.assertEqual(len(client1.calls), len(responses_c1))
        for call_idx, (call, orig_call) in enumerate(zip(client1.calls, [c for c in expected_calls if c["case"] == "case-lme-001"])):
            self.assertEqual(call["prompt"], orig_call["prompt"])
            h = hashlib.sha1(call["prompt"].encode("utf-8")).hexdigest()
            self.assertEqual(h, orig_call["hash"])

        self.assertEqual(len(client2.calls), len(responses_c2))
        for call_idx, (call, orig_call) in enumerate(zip(client2.calls, [c for c in expected_calls if c["case"] == "case-lme-002"])):
            self.assertEqual(call["prompt"], orig_call["prompt"])
            h = hashlib.sha1(call["prompt"].encode("utf-8")).hexdigest()
            self.assertEqual(h, orig_call["hash"])

        # 4. Compare Metrics Counters
        self.assertEqual(metrics1["question_id"], "case-lme-001")
        self.assertEqual(metrics1["turns"], 4)
        self.assertEqual(metrics1["ontology"], 6)

        self.assertEqual(metrics2["question_id"], "case-lme-002")
        self.assertEqual(metrics2["turns"], 2)
        self.assertEqual(metrics2["ontology"], 4)

        # 5. Compare All Generated Files (notes, ontology.md, cache jsons) to the Golden Directory
        for case_id in ["case-lme-001", "case-lme-002"]:
            case_out_dir = self.base_out_dir / case_id
            case_golden_dir = self.golden_dir / case_id
            
            # Check all golden files exist in generated directory
            golden_files = list(case_golden_dir.glob("*"))
            self.assertGreater(len(golden_files), 0)

            for g_file in golden_files:
                out_name = self._get_mapped_filename(g_file.name)
                out_file = case_out_dir / out_name
                self.assertTrue(out_file.exists(), f"File {out_name} not found in output directory")
                
                # Check contents match exactly
                g_content = g_file.read_text(encoding="utf-8")
                out_content = out_file.read_text(encoding="utf-8")
                
                if g_file.suffix == ".json":
                    def deep_parsed(v):
                        if isinstance(v, str):
                            try:
                                return deep_parsed(json.loads(v))
                            except Exception:
                                return v
                        elif isinstance(v, dict):
                            return {
                                k: deep_parsed(val)
                                for k, val in v.items()
                                if k not in ("evidence_matcher_version", "repair_policy_version", "extraction_policy_version", "extraction_schema_version", "policy_version")

                            }
                        elif isinstance(v, list):
                            return [deep_parsed(x) for x in v]
                        return v

                    self.assertEqual(deep_parsed(json.loads(g_content)), deep_parsed(json.loads(out_content)))
                else:
                    self.assertEqual(g_content, out_content)

    def test_longmemeval_resume_behavior(self):
        # Load expected calls
        with open(self.golden_dir / "expected_calls.json", "r", encoding="utf-8") as f:
            expected_calls = json.load(f)

        responses_c2 = [c["response"] for c in expected_calls if c["case"] == "case-lme-002"]
        cases = load_dataset(self.fixture_path)
        case = cases[1] # Case 2

        # Run 1: Program responses for session-d, then crash on session-e
        responses_run1 = responses_c2[:4] + [RuntimeError("Simulated LLM crash")]
        client1 = ScriptedLLMClient(responses_run1)
        
        # Ingestion should fail on the simulated crash
        log_file1 = io.StringIO()
        with self.assertRaises(RuntimeError):
            _process_one_case_impl(
                case=case,
                base_out_dir=self.base_out_dir,
                llm=client1,
                provider="mock",
                no_cache=False,
                verbose=False,
                log_file=log_file1
            )

        case_dir = self.base_out_dir / "case-lme-002"
        self.assertTrue(case_dir.exists())

        # Verify session-d notes were written (2026-07-23-001)
        session_d_notes = sorted(list(case_dir.glob("2026-07-23-*.md")))
        self.assertEqual(len(session_d_notes), 1)
        # Verify session-e was not processed yet (no 2026-07-24-*.md notes)
        session_e_notes = list(case_dir.glob("2026-07-24-*.md"))
        self.assertEqual(len(session_e_notes), 0)

        # Run 2: Re-run with remaining responses (4 responses for session-e)
        responses_run2 = responses_c2[4:]
        client2 = ScriptedLLMClient(responses_run2)
        log_file2 = io.StringIO()
        
        metrics2 = _process_one_case_impl(
            case=case,
            base_out_dir=self.base_out_dir,
            llm=client2,
            provider="mock",
            no_cache=False,
            verbose=False,
            log_file=log_file2
        )

        # Verify completed interactions were skipped and no duplicates occurred
        self.assertEqual(client2.call_count, len(responses_run2))
        
        # Verify total notes and ontology.md exist and match the clean golden ones
        for g_file in (self.golden_dir / "case-lme-002").glob("*"):
            out_name = self._get_mapped_filename(g_file.name)
            out_file = case_dir / out_name
            self.assertTrue(out_file.exists())
            
            g_content = g_file.read_text(encoding="utf-8")
            out_content = out_file.read_text(encoding="utf-8")
            
            if g_file.suffix == ".json":
                def deep_parsed(v):
                    if isinstance(v, str):
                        try:
                            return deep_parsed(json.loads(v))
                        except Exception:
                            return v
                    elif isinstance(v, dict):
                        return {
                            k: deep_parsed(val)
                            for k, val in v.items()
                            if k not in ("evidence_matcher_version", "repair_policy_version", "extraction_policy_version", "extraction_schema_version", "policy_version")

                        }
                    elif isinstance(v, list):
                        return [deep_parsed(x) for x in v]
                    return v

                self.assertEqual(deep_parsed(json.loads(g_content)), deep_parsed(json.loads(out_content)))
            else:
                self.assertEqual(g_content, out_content)

    def test_longmemeval_parallel_concurrency(self):
        from concurrent.futures import ThreadPoolExecutor
        # Load expected calls
        with open(self.golden_dir / "expected_calls.json", "r", encoding="utf-8") as f:
            expected_calls = json.load(f)

        responses_c1 = [c["response"] for c in expected_calls if c["case"] == "case-lme-001"]
        responses_c2 = [c["response"] for c in expected_calls if c["case"] == "case-lme-002"]
        cases = load_dataset(self.fixture_path)

        client1 = ScriptedLLMClient(responses_c1)
        client2 = ScriptedLLMClient(responses_c2)
        log_file1 = io.StringIO()
        log_file2 = io.StringIO()

        def run_worker(case, client, log_file):
            return _process_one_case_impl(
                case=case,
                base_out_dir=self.base_out_dir,
                llm=client,
                provider="mock",
                no_cache=False,
                verbose=False,
                log_file=log_file
            )

        # Run Case 1 and Case 2 in parallel threads
        with ThreadPoolExecutor(max_workers=2) as executor:
            fut1 = executor.submit(run_worker, cases[0], client1, log_file1)
            fut2 = executor.submit(run_worker, cases[1], client2, log_file2)
            
            metrics1 = fut1.result()
            metrics2 = fut2.result()

        # Verify both completed without resource contention
        self.assertEqual(metrics1["question_id"], "case-lme-001")
        self.assertEqual(metrics2["question_id"], "case-lme-002")

        # Verify output files for both cases are fully written and correct
        for case_id in ["case-lme-001", "case-lme-002"]:
            case_out_dir = self.base_out_dir / case_id
            case_golden_dir = self.golden_dir / case_id
            for g_file in case_golden_dir.glob("*"):
                out_name = self._get_mapped_filename(g_file.name)
                out_file = case_out_dir / out_name
                self.assertTrue(out_file.exists())
                g_content = g_file.read_text(encoding="utf-8")
                out_content = out_file.read_text(encoding="utf-8")
                if g_file.suffix == ".json":
                    def deep_parsed(v):
                        if isinstance(v, str):
                            try:
                                return deep_parsed(json.loads(v))
                            except Exception:
                                return v
                        elif isinstance(v, dict):
                            return {
                                k: deep_parsed(val)
                                for k, val in v.items()
                                if k not in ("evidence_matcher_version", "repair_policy_version", "extraction_policy_version", "extraction_schema_version", "policy_version")

                            }
                        elif isinstance(v, list):
                            return [deep_parsed(x) for x in v]
                        return v

                    self.assertEqual(deep_parsed(json.loads(g_content)), deep_parsed(json.loads(out_content)))
                else:
                    self.assertEqual(g_content, out_content)

    def test_longmemeval_evaluation_baseline(self):
        import subprocess
        import csv
        import sys
        
        output_csv = self.temp_dir / "eval_out.csv"
        cmd = [
            sys.executable,
            "src/evaluations/offline_eval.py",
            "--dataset", str(self.fixture_path),
            "--preextracted-dir", str(self.golden_dir),
            "--output", str(output_csv),
            "--llm", "dummy"
        ]
        
        # Run offline evaluation via subprocess
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        
        # Verify summary output prints correct stats
        self.assertIn("Recall@1:        0.5000", res.stdout)
        self.assertIn("Recall@3:        1.0000", res.stdout)
        self.assertIn("Recall@5:        1.0000", res.stdout)
        self.assertIn("MRR:             1.0000", res.stdout)
        self.assertIn("Answer F1:       0.0000", res.stdout)
        self.assertIn("Exact Match:     0.0000", res.stdout)
        
        # Read the generated CSV and verify the rows
        self.assertTrue(output_csv.exists())
        with open(output_csv, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
            
        self.assertEqual(len(rows), 2)
        
        # Check Row 1 (Case 1)
        self.assertEqual(rows[0]["question_id"], "case-lme-001")
        self.assertEqual(rows[0]["predicted"], "A dummy response")
        self.assertEqual(rows[0]["recall_at_1"], "0.5")
        self.assertEqual(rows[0]["mrr"], "1.0")
        self.assertEqual(rows[0]["file_1"], "2026-07-21-003-destination-121898.md")
        self.assertEqual(rows[0]["session_1"], "session-b")
        
        # Check Row 2 (Case 2)
        self.assertEqual(rows[1]["question_id"], "case-lme-002")
        self.assertEqual(rows[1]["predicted"], "A dummy response")
        self.assertEqual(rows[1]["recall_at_1"], "0.5")
        self.assertEqual(rows[1]["mrr"], "1.0")
        self.assertEqual(rows[1]["file_1"], "2026-07-24-001-purchase-976927.md")
        self.assertEqual(rows[1]["session_1"], "session-e")
