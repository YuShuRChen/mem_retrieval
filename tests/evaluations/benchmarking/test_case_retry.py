import unittest
from tests.ingestion_helpers import normalize_benchmark_case
import tempfile
import shutil
from pathlib import Path
from datetime import date, datetime

from src.ingestion.retry import (
    CaseRetryConfig,
    run_case_with_retry,
    is_transient_exception,
)
from src.benchmarks.contracts import (
    BenchmarkCase,
    BenchmarkInteraction,
)
from src.ingestion.contracts import IngestionCaseResult
from src.methods.tag_graph.ingestion.runtime import (
    FourPassCaseRunner,
    FourPassIngestionConfig,
)
from tests.evaluations.benchmarking.test_ingestion_runner import FakePipeline, FakeStore

class TestCaseRetry(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.sleep_calls = []
        
        def mock_sleep(seconds):
            self.sleep_calls.append(seconds)
            
        self.sleep_fn = mock_sleep

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    def test_immediate_success(self):
        calls = 0
        def op():
            nonlocal calls
            calls += 1
            return IngestionCaseResult(
                source="b", case_id="c", output_dir=self.temp_dir,
                interactions=(), processed_count=0, skipped_count=0, failed_count=0,
                metrics={}
            )
            
        config = CaseRetryConfig(max_attempts=3)
        res = run_case_with_retry(
            op, case_id="c", config=config,
            is_transient_fn=lambda e: True, sleep_fn=self.sleep_fn
        )
        self.assertEqual(calls, 1)
        self.assertEqual(len(self.sleep_calls), 0)

    def test_transient_failure_then_success(self):
        calls = 0
        def op():
            nonlocal calls
            calls += 1
            if calls == 1:
                raise IOError("Transient connection reset")
            return IngestionCaseResult(
                source="b", case_id="c", output_dir=self.temp_dir,
                interactions=(), processed_count=0, skipped_count=0, failed_count=0,
                metrics={}
            )
            
        config = CaseRetryConfig(max_attempts=3, initial_wait_seconds=5.0)
        attempts = []
        retries = []
        
        def on_attempt(num, total):
            attempts.append(num)
            
        def on_retry(num, exc, wait):
            retries.append((num, type(exc).__name__, wait))

        res = run_case_with_retry(
            op, case_id="c", config=config,
            is_transient_fn=lambda e: "Transient" in str(e),
            sleep_fn=self.sleep_fn, on_attempt=on_attempt, on_retry=on_retry
        )
        
        self.assertEqual(calls, 2)
        self.assertEqual(self.sleep_calls, [5.0])
        self.assertEqual(attempts, [1, 2])
        self.assertEqual(retries, [(1, "OSError", 5.0)])

    def test_exponential_waits_and_cap(self):
        calls = 0
        def op():
            nonlocal calls
            calls += 1
            if calls < 4:
                raise IOError("Transient error")
            return IngestionCaseResult(
                source="b", case_id="c", output_dir=self.temp_dir,
                interactions=(), processed_count=0, skipped_count=0, failed_count=0,
                metrics={}
            )
            
        config = CaseRetryConfig(
            max_attempts=4, initial_wait_seconds=5.0,
            backoff_multiplier=2.0, max_wait_seconds=15.0
        )
        
        res = run_case_with_retry(
            op, case_id="c", config=config,
            is_transient_fn=lambda e: True, sleep_fn=self.sleep_fn
        )
        
        self.assertEqual(calls, 4)
        # Attempt 1 -> fails -> wait 5.0 * 2^0 = 5.0
        # Attempt 2 -> fails -> wait 5.0 * 2^1 = 10.0
        # Attempt 3 -> fails -> wait 5.0 * 2^2 = 20.0 -> capped at 15.0
        self.assertEqual(self.sleep_calls, [5.0, 10.0, 15.0])

    def test_exhaustion(self):
        calls = 0
        def op():
            nonlocal calls
            calls += 1
            raise IOError("Transient error")
            
        config = CaseRetryConfig(max_attempts=3)
        with self.assertRaises(IOError):
            run_case_with_retry(
                op, case_id="c", config=config,
                is_transient_fn=lambda e: True, sleep_fn=self.sleep_fn
            )
            
        self.assertEqual(calls, 3)
        # The default case cooldown is deliberately short because every case
        # failure has already exhausted the provider-request retry budget.
        self.assertEqual(self.sleep_calls, [15.0, 30.0])

    def test_nontransient_failures_no_retry(self):
        # ValueError is non-transient
        calls = 0
        def op():
            nonlocal calls
            calls += 1
            raise ValueError("Invalid format in response")
            
        config = CaseRetryConfig(max_attempts=3)
        with self.assertRaises(ValueError):
            run_case_with_retry(
                op, case_id="c", config=config,
                is_transient_fn=lambda e: isinstance(e, IOError), sleep_fn=self.sleep_fn
            )
            
        self.assertEqual(calls, 1)
        self.assertEqual(len(self.sleep_calls), 0)

    def test_invalid_config(self):
        with self.assertRaises(ValueError):
            CaseRetryConfig(max_attempts=0)
        with self.assertRaises(ValueError):
            CaseRetryConfig(initial_wait_seconds=-1.0)
        with self.assertRaises(ValueError):
            CaseRetryConfig(backoff_multiplier=0)
        with self.assertRaises(ValueError):
            CaseRetryConfig(max_wait_seconds=-5.0)

    def test_resume_based_retry_integration(self):
        # 12. Resume-based retry behavior integration
        dt = datetime(2026, 7, 21, 10, 0)
        
        inter1 = BenchmarkInteraction(
            interaction_id="t1", source_id="s1", user_text="U1", assistant_text="A1",
            occurred_at=dt, note_date=dt.date()
        )
        inter2 = BenchmarkInteraction(
            interaction_id="t2", source_id="s1", user_text="U2", assistant_text="A2",
            occurred_at=dt, note_date=dt.date()
        )
        
        case = BenchmarkCase(
            benchmark="locomo", case_id="c1", display_name="C1",
            interactions=(inter1, inter2)
        )
        
        pipeline = FakePipeline()
        def p_factory(case_dir, log_fn):
            return pipeline
            
        store = None
        def s_factory(case_dir):
            nonlocal store
            store = FakeStore(case_dir)
            return store
            
        runner = FourPassCaseRunner(
            pipeline_factory=p_factory,
            store_factory=s_factory,
            config=FourPassIngestionConfig(resume=True)
        )
        
        calls = 0
        def operation():
            nonlocal calls
            calls += 1
            if calls == 1:
                # First run: writes note 1, then pipeline fails
                # Write first note manually/through runner
                # We can mock pipeline.process_turn to raise IOError on second turn
                def failing_turn(turn, current_tags, context_log="", status_callback=None):
                    if len(pipeline.calls) == 1:
                        # Fail on second call
                        raise IOError("Transient exception")
                    # First call succeeds
                    return FakePipeline.process_turn(
                        pipeline, turn=turn, current_tags=current_tags,
                        context_log=context_log, status_callback=status_callback
                    )
                pipeline.process_turn = failing_turn
            else:
                # Second run: restore pipeline to success
                pipeline.process_turn = lambda turn, current_tags, context_log="", status_callback=None: FakePipeline.process_turn(
                    pipeline, turn=turn, current_tags=current_tags,
                    context_log=context_log, status_callback=status_callback
                )
                
            return runner.ingest_case(normalize_benchmark_case(case), output_dir=self.temp_dir)

        config = CaseRetryConfig(max_attempts=2, initial_wait_seconds=1.0)
        res = run_case_with_retry(
            operation, case_id="c1", config=config,
            is_transient_fn=lambda e: True, sleep_fn=self.sleep_fn
        )
        
        self.assertEqual(calls, 2)
        self.assertEqual(res.processed_count, 2)
        # The second run skipped note 1 because it was already written in run 1!
        self.assertEqual(res.skipped_count, 1)
