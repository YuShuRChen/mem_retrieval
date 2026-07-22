import unittest
import tempfile
import shutil
from pathlib import Path
from datetime import date, datetime

from src.evaluations.benchmarking.contracts import BenchmarkCase, BenchmarkInteraction
from src.evaluations.benchmarks.longmemeval import LongMemEvalAdapter
from src.evaluations.benchmarking.ingestion_runner import BenchmarkIngestionRunner
from src.evaluations.longmemeval_loader import load_dataset
from tests.evaluations.benchmarking.test_ingestion_runner import FakePipeline, FakeStore

class TestLongMemEvalRunnerCharacterization(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.output_dir = self.temp_dir / "case-out"
        self.fixture_path = Path(__file__).resolve().parent.parent.parent / "fixtures/benchmarks/longmemeval/minimal.json"
        
        self.adapter = LongMemEvalAdapter()
        self.pipeline = FakePipeline()
        self.store = None
        
        def p_factory(case_dir, log_fn):
            return self.pipeline
            
        def s_factory(case_dir):
            self.store = FakeStore(case_dir)
            return self.store
            
        self.p_factory = p_factory
        self.s_factory = s_factory

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    def test_longmemeval_characterization_parity(self):
        # 34. LongMemEval Characterization Parity Test
        # 1. Load the case through adapter
        cases = self.adapter.load_cases(self.fixture_path)
        self.assertEqual(len(cases), 2)
        
        case = cases[0]
        
        # 2. Ingest through the generic runner
        runner = BenchmarkIngestionRunner(
            pipeline_factory=self.p_factory,
            store_factory=self.s_factory
        )
        
        res = runner.ingest_case(case, output_dir=self.output_dir)
        
        # Verify the sequence of calls matching production ingestion
        self.assertEqual(res.processed_count, len(case.interactions))
        self.assertEqual(len(self.pipeline.calls), len(case.interactions))
        
        # Trace and compare prefix values and history contexts
        expected_prefixes = []
        expected_histories = []
        
        # Re-run same logic manually simulating production turns sequence
        legacy_cases = load_dataset(self.fixture_path)
        leg_case = legacy_cases[0]
        leg_sorted_sessions = sorted(leg_case.sessions, key=lambda s: s.as_datetime())
        
        day_counters = {}
        prev_u = ""
        prev_a = ""
        for session in leg_sorted_sessions:
            s_date_str = session.as_date().isoformat()
            for t_idx in range(0, len(session.turns), 2):
                day_counters[s_date_str] = day_counters.get(s_date_str, 0) + 1
                turn_num = day_counters[s_date_str]
                
                u_text = session.turns[t_idx].content.strip()
                a_text = session.turns[t_idx+1].content.strip() if t_idx + 1 < len(session.turns) else ""
                
                if not u_text:
                    continue
                    
                expected_prefixes.append(f"{s_date_str}-{turn_num:03d}-")
                if prev_u or prev_a:
                    expected_histories.append(f"User: {prev_u}\nAssistant: {prev_a}")
                else:
                    expected_histories.append("None")
                    
                prev_u = u_text
                prev_a = a_text
                
        # Assert generic runner matches these exact prefixes and histories
        for idx, (call, remember_call) in enumerate(zip(self.pipeline.calls, self.store.remember_calls)):
            # Note file name starts with prefix
            note_path = res.interactions[idx].note_path
            self.assertTrue(note_path.name.startswith(expected_prefixes[idx]))
            
            # History context matches
            self.assertEqual(call["turn"].history_context, expected_histories[idx])
