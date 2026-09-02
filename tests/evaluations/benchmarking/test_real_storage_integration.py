import unittest
from tests.ingestion_helpers import normalize_benchmark_case
import tempfile
import shutil
from pathlib import Path
from datetime import date, datetime

from src.benchmarks.contracts import BenchmarkCase, BenchmarkInteraction
from src.methods.tag_graph.ingestion.store import FileTagGraphStore
from src.methods.tag_graph.ingestion.runtime import FourPassCaseRunner, FourPassIngestionConfig
from tests.evaluations.benchmarking.test_ingestion_runner import FakePipeline

class TestRealStorageIntegration(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.output_dir = self.temp_dir / "real-case-out"
        self.output_dir.mkdir()
        
        self.pipeline = FakePipeline()
        def p_factory(case_dir, log_fn):
            return self.pipeline
            
        def s_factory(case_dir):
            return FileTagGraphStore(case_dir)
            
        self.p_factory = p_factory
        self.s_factory = s_factory

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    def test_real_storage_runner_integration(self):
        # 35. Real-Storage Integration Test
        dt = datetime(2026, 7, 21, 10, 0)
        
        inter1 = BenchmarkInteraction(
            interaction_id="t1", source_id="s1", user_text="Hello", assistant_text="Hi",
            occurred_at=dt, note_date=dt.date()
        )
        inter2 = BenchmarkInteraction(
            interaction_id="t2", source_id="s1", user_text="Hobbies", assistant_text="Chess",
            occurred_at=dt, note_date=dt.date()
        )
        
        case = BenchmarkCase(
            benchmark="locomo", case_id="c1", display_name="C1",
            interactions=(inter1, inter2)
        )
        
        runner = FourPassCaseRunner(
            pipeline_factory=self.p_factory,
            store_factory=self.s_factory,
            config=FourPassIngestionConfig(resume=False)
        )
        
        res = runner.ingest_case(normalize_benchmark_case(case), output_dir=self.output_dir)
        
        # Verify note creation on disk
        note_paths = [inter_res.note_path for inter_res in res.interactions]
        self.assertEqual(len(note_paths), 2)
        self.assertTrue(note_paths[0].exists())
        self.assertTrue(note_paths[1].exists())
        
        # Verify note Markdown content
        content1 = note_paths[0].read_text(encoding="utf-8")
        self.assertIn("Hello", content1)
        self.assertIn("Hi", content1)
        
        # Verify second interaction sees updated ontology from first turn ("topic/hobby")
        self.assertEqual(self.pipeline.calls[0]["current_tags"], [])
        self.assertEqual(self.pipeline.calls[1]["current_tags"], ["topic", "topic/hobby"])
        
        # Verify resume skip works
        runner_resume = FourPassCaseRunner(
            pipeline_factory=self.p_factory,
            store_factory=self.s_factory,
            config=FourPassIngestionConfig(resume=True)
        )
        
        # Wipe pipeline calls
        self.pipeline.calls.clear()
        
        res_resume = runner_resume.ingest_case(normalize_benchmark_case(case), output_dir=self.output_dir)
        self.assertEqual(res_resume.skipped_count, 2)
        # Pipeline not called
        self.assertEqual(len(self.pipeline.calls), 0)
