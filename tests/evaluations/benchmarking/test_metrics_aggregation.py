import unittest
from pathlib import Path

from src.evaluations.benchmarking.contracts import (
    IngestionCaseResult,
    InteractionIngestionResult,
)
from src.evaluations.benchmarking.metrics_aggregation import (
    empty_ingestion_metrics,
    add_ingestion_metrics,
    aggregate_case_metrics,
    extract_ingestion_metric_details,
    summarize_case_results,
    INGESTION_METRIC_KEYS,
)

class TestMetricsAggregation(unittest.TestCase):
    def test_empty_metrics(self):
        metrics = empty_ingestion_metrics()
        self.assertEqual(len(metrics), len(INGESTION_METRIC_KEYS))
        for k in INGESTION_METRIC_KEYS:
            self.assertEqual(metrics[k], 0)

    def test_add_ingestion_metrics(self):
        dest = empty_ingestion_metrics()
        
        # Test numeric strings, normal integers, and missing keys
        source = {
            "pass3_proposed": 5,
            "pass3_retained": "3",  # numeric string
            "pass3_discarded": 2,
            "pass3_expected": None,  # None value
            # pass3_lost is missing
            "pass4_proposed": "invalid",  # malformed value
            "unknown_key": 999  # unknown key
        }
        
        add_ingestion_metrics(dest, source)
        
        self.assertEqual(dest["pass3_proposed"], 5)
        self.assertEqual(dest["pass3_retained"], 3)
        self.assertEqual(dest["pass3_discarded"], 2)
        self.assertEqual(dest["pass3_expected"], 0)
        self.assertEqual(dest["pass3_lost"], 0)
        self.assertEqual(dest["pass4_proposed"], 0)
        self.assertNotIn("unknown_key", dest)

    def test_aggregate_case_metrics_and_mutation(self):
        # Two case results
        res1 = IngestionCaseResult(
            benchmark="b1", case_id="c1", output_dir=Path("."),
            interactions=(), processed_count=0, skipped_count=0, failed_count=0,
            metrics={"pass3_proposed": 2, "pass4_retained": 1}
        )
        res2 = IngestionCaseResult(
            benchmark="b1", case_id="c2", output_dir=Path("."),
            interactions=(), processed_count=0, skipped_count=0, failed_count=0,
            metrics={"pass3_proposed": 3, "pass4_retained": 4}
        )
        
        agg = aggregate_case_metrics([res1, res2])
        self.assertEqual(agg["pass3_proposed"], 5)
        self.assertEqual(agg["pass4_retained"], 5)
        
        # Verify no mutation of source mappings
        self.assertEqual(res1.metrics["pass3_proposed"], 2)
        self.assertEqual(res2.metrics["pass4_retained"], 4)

    def test_extract_ingestion_metric_details(self):
        metrics = {
            "mapping": {
                "proposed": 1,
                "lost_candidate_ids": ["c1", "c2"]
            },
            "warnings": ["something went wrong"]
        }
        details = extract_ingestion_metric_details(metrics)
        self.assertEqual(details["lost_candidate_ids"], ["c1", "c2"])
        self.assertEqual(details["warnings"], ["something went wrong"])

    def test_summarize_case_results(self):
        inter1 = InteractionIngestionResult(
            interaction_id="t1", note_path=Path("."), skipped_existing=True,
            memory_worthy=True, stage_status={}, metrics={}
        )
        inter2 = InteractionIngestionResult(
            interaction_id="t2", note_path=Path("."), skipped_existing=False,
            memory_worthy=True, stage_status={}, metrics={}
        )
        
        res1 = IngestionCaseResult(
            benchmark="b1", case_id="c1", output_dir=Path("."),
            interactions=(inter1, inter2), processed_count=2, skipped_count=1, failed_count=0,
            metrics={"pass3_proposed": 2}
        )
        
        summary = summarize_case_results([res1])
        self.assertEqual(summary.total_cases, 1)
        self.assertEqual(summary.succeeded_cases, 1)
        self.assertEqual(summary.failed_cases, 0)
        self.assertEqual(summary.skipped_interactions, 1)
        self.assertEqual(summary.processed_interactions, 2)
        self.assertEqual(summary.metrics["pass3_proposed"], 2)
