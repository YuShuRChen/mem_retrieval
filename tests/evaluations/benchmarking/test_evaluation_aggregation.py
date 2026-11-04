import unittest

from src.benchmarks.contracts import QueryEvaluationResult
from src.evaluations.evaluation.aggregation import (
    aggregate_query_results,
    aggregate_by_question_type,
)


class TestEvaluationAggregation(unittest.TestCase):
    def test_aggregate_empty_results(self):
        agg = aggregate_query_results([])
        self.assertEqual(agg["success_count"], 0)
        self.assertEqual(agg["failed_count"], 0)
        self.assertEqual(agg["mrr"], 0.0)

    def test_aggregate_multiple_results(self):
        res1 = QueryEvaluationResult(
            benchmark="longmemeval", case_id="c1", query_id="q1", question_type="t1", question="q", gold_answer="a", predicted_answer="a",
            reciprocal_rank=1.0, hit_at={1: 1.0, 5: 1.0}, recall_at={1: 1.0, 5: 1.0}, answer_f1=1.0, answer_exact_match=1.0, answer_primary_score=1.0
        )
        res2 = QueryEvaluationResult(
            benchmark="longmemeval", case_id="c1", query_id="q2", question_type="t1", question="q", gold_answer="a", predicted_answer="b",
            reciprocal_rank=0.5, hit_at={1: 0.0, 5: 1.0}, recall_at={1: 0.0, 5: 1.0}, answer_f1=0.0, answer_exact_match=0.0, answer_primary_score=0.0
        )
        res3 = QueryEvaluationResult(
            benchmark="longmemeval", case_id="c1", query_id="q3", question_type="t2", question="q", gold_answer="a", predicted_answer="b",
            reciprocal_rank=0.0, hit_at={1: 0.0, 5: 0.0}, recall_at={1: 0.0, 5: 0.0}, answer_f1=None, answer_exact_match=None,
            error="Query failed" # This one is failed/error!
        )

        results = [res1, res2, res3]
        agg = aggregate_query_results(results)

        # 2 successful, 1 failed
        self.assertEqual(agg["success_count"], 2)
        self.assertEqual(agg["failed_count"], 1)
        # MRR is (1.0 + 0.5) / 2 = 0.75
        self.assertEqual(agg["mrr"], 0.75)
        # Hit@1 is (1.0 + 0.0) / 2 = 0.5
        self.assertEqual(agg["hit_at_1"], 0.5)
        self.assertEqual(agg["hit_at_5"], 1.0)
        # Answer F1 is (1.0 + 0.0) / 2 = 0.5
        self.assertEqual(agg["answer_f1"], 0.5)
        self.assertEqual(agg["answer_primary_score"], 0.5)

        # Test grouping by type
        by_type = aggregate_by_question_type(results)
        self.assertEqual(len(by_type), 2)
        self.assertEqual(by_type["t1"]["success_count"], 2)
        self.assertEqual(by_type["t2"]["success_count"], 0)
        self.assertEqual(by_type["t2"]["failed_count"], 1)
