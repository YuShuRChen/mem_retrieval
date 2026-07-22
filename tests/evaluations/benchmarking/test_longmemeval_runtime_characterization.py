import unittest
import tempfile
import shutil
from pathlib import Path
from datetime import date

from src.evaluations.benchmarking.contracts import IngestionCaseResult, InteractionIngestionResult
from src.evaluations.benchmarking.runtime_contracts import CaseRunSummary
from src.evaluations.benchmarking.metrics_aggregation import (
    aggregate_case_metrics,
    summarize_case_results,
    INGESTION_METRIC_KEYS,
)
from src.evaluations.benchmarking.case_retry import CaseRetryConfig, run_case_with_retry
from src.evaluations.benchmarking.diagnostics import analyze_tags, TagDiagnostics

# Re-import from existing longmemeval production files for comparison
from src.evaluations.longmemeval_to_taggraph import is_transient_exception

class TestLongMemEvalRuntimeCharacterization(unittest.TestCase):
    def test_metrics_aggregation_parity(self):
        # 26. Metric aggregation parity comparison
        # Dummy case results representing turn outcomes
        res1 = IngestionCaseResult(
            benchmark="longmemeval", case_id="c1", output_dir=Path("."),
            interactions=(), processed_count=2, skipped_count=0, failed_count=0,
            metrics={
                "pass3_proposed": 4, "pass3_retained": 3, "pass3_discarded": 1,
                "pass3_expected": 4, "pass3_lost": 1, "pass4_proposed": 2,
                "pass4_retained": 2, "pass4_discarded": 0, "turns_zero_surviving_tags": 0
            }
        )
        res2 = IngestionCaseResult(
            benchmark="longmemeval", case_id="c2", output_dir=Path("."),
            interactions=(), processed_count=1, skipped_count=1, failed_count=0,
            metrics={
                "pass3_proposed": 2, "pass3_retained": 2, "pass3_discarded": 0,
                "pass3_expected": 2, "pass3_lost": 0, "pass4_proposed": 1,
                "pass4_retained": 1, "pass4_discarded": 0, "turns_zero_surviving_tags": 1
            }
        )
        
        # Aggregate using our generic helper
        agg = aggregate_case_metrics([res1, res2])
        
        # Verify correctness
        self.assertEqual(agg["pass3_proposed"], 6)
        self.assertEqual(agg["pass3_retained"], 5)
        self.assertEqual(agg["pass3_expected"], 6)
        self.assertEqual(agg["pass3_lost"], 1)
        self.assertEqual(agg["turns_zero_surviving_tags"], 1)

    def test_case_retry_attempts_parity(self):
        # Verify retry configuration maps to production logic:
        # Range 1 to 4 is max 3 attempts.
        config = CaseRetryConfig(
            max_attempts=3,
            initial_wait_seconds=60.0,
            backoff_multiplier=2.0,
            max_wait_seconds=120.0
        )
        
        calls = 0
        def failing_operation():
            nonlocal calls
            calls += 1
            raise IOError("connection error occurred")
            
        sleep_delays = []
        def sleep_mock(sec):
            sleep_delays.append(sec)
            
        with self.assertRaises(IOError):
            run_case_with_retry(
                failing_operation,
                case_id="case-retry-test",
                config=config,
                is_transient_fn=is_transient_exception,
                sleep_fn=sleep_mock
            )
            
        # Attempts should be exactly 3
        self.assertEqual(calls, 3)
        # First retry wait is 60.0. Second is 120.0. (Parity with time.sleep(60 * case_attempt))
        self.assertEqual(sleep_delays, [60.0, 120.0])

    def test_diagnostics_calculation_parity(self):
        # Tags dataset mock
        tags = ["who/person/john", "what/car/tesla", "where/home", "when/day", "why/visit"]
        
        # Call generic diagnostics analysis
        diag = analyze_tags(tags, extraction_failures_count=0, num_top_level_parents=2)
        
        # Verify depths:
        # who/person/john -> depth 3 (hierarchical)
        # what/car/tesla -> depth 3 (hierarchical)
        # where/home -> depth 2 (hierarchical)
        # when/day -> depth 2 (hierarchical)
        # why/visit -> depth 2 (hierarchical)
        # Total tags = 5. All 5 are hierarchical. Average depth = (3+3+2+2+2)/5 = 2.4.
        # Pct >= 2 is 100.0%.
        self.assertEqual(diag.pct_depth_ge_2, 100.0)
        self.assertEqual(diag.avg_depth, 2.4)
        self.assertEqual(diag.flat_tags_count, 0)
        self.assertEqual(diag.num_top_level_parents, 2)
