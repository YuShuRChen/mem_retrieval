import unittest
from pathlib import Path

from src.benchmarks.longmemeval import LongMemEvalAdapter
from src.evaluations.evaluation.runner import (
    BenchmarkEvaluationRunner,
    EvaluationConfig,
)
from src.evaluations.evaluation.protocols import RawRetrievedItem
from tests.evaluations.benchmarking.test_evaluation_runner import FakeRetriever, FakeAnswerGenerator
from src.evaluations.evaluation.answer_metrics import DefaultAnswerScorer


class TestLongMemEvalEvaluationCharacterization(unittest.TestCase):
    def setUp(self):
        self.repo_root = Path(__file__).resolve().parent.parent.parent.parent
        self.fixture_path = self.repo_root / "tests/fixtures/benchmarks/longmemeval/minimal.json"
        self.case_dir_root = self.repo_root / "tests/fixtures/benchmarks/longmemeval/expected_ingestion"
        self.adapter = LongMemEvalAdapter()

    def test_longmemeval_characterization_parity(self):
        cases = self.adapter.load_cases(self.fixture_path)
        queries = self.adapter.load_queries(self.fixture_path)

        self.assertEqual(len(cases), 2)
        self.assertEqual(len(queries), 2)

        # Build mock retrievers returning same files as in production evaluation tests
        # Case 1 (case-lme-001):
        # retrieved: 2026-07-21-003-destination-121898.md (session-a)
        #            2026-07-21-001-purchase-1be4a0.md (session-a)
        # The first note contains one exact answer message. The second comes
        # from another turn in a gold session but is not itself evidence.
        retriever_1 = FakeRetriever([
            RawRetrievedItem(filename="2026-07-21-003-destination-121898.md", score=0.99),
            RawRetrievedItem(filename="2026-07-21-001-purchase-1be4a0.md", score=0.95),
        ])

        # Case 2 (case-lme-002):
        # retrieved: 2026-07-24-001-purchase-976927.md (session-e)
        retriever_2 = FakeRetriever([
            RawRetrievedItem(filename="2026-07-24-001-purchase-976927.md", score=0.99),
        ])

        # Exact note evaluation must retain multiple notes from one session.
        config = EvaluationConfig(
            retrieval_depth=5,
            deduplicate_by_source_id=False,
            answer_context_limit=5
        )

        gen = FakeAnswerGenerator("A dummy response")
        scorer = DefaultAnswerScorer()

        # Evaluate Case 1
        runner_1 = BenchmarkEvaluationRunner(
            adapter=self.adapter,
            retriever_factory=lambda case_dir: retriever_1,
            answer_generator=gen,
            answer_scorer=scorer,
            config=config
        )
        res_1 = runner_1.evaluate_case(
            case=cases[0],
            queries=[queries[0]],
            case_dir=self.case_dir_root / "case-lme-001"
        )
        q_res_1 = res_1.queries[0]

        # Verify Case 1 metrics
        # One of two exact answer-bearing notes is retrieved. The second result
        # is not credited merely because its session is gold.
        self.assertEqual(q_res_1.reciprocal_rank, 1.0)
        self.assertEqual(q_res_1.recall_at[1], 0.5)
        self.assertEqual(q_res_1.recall_at[3], 0.5)
        self.assertEqual(q_res_1.recall_at[5], 0.5)
        self.assertEqual(q_res_1.predicted_answer, "A dummy response")
        self.assertEqual(q_res_1.answer_f1, 0.0) # compared to 'A' or whatever the gold answer was
        self.assertEqual(q_res_1.answer_exact_match, 0.0)

        # Evaluate Case 2
        runner_2 = BenchmarkEvaluationRunner(
            adapter=self.adapter,
            retriever_factory=lambda case_dir: retriever_2,
            answer_generator=gen,
            answer_scorer=scorer,
            config=config
        )
        res_2 = runner_2.evaluate_case(
            case=cases[1],
            queries=[queries[1]],
            case_dir=self.case_dir_root / "case-lme-002"
        )
        q_res_2 = res_2.queries[0]

        # Verify Case 2 metrics
        # recall_at_1 = 0.5 (session-e is retrieved, but not the other answer session)
        self.assertEqual(q_res_2.reciprocal_rank, 1.0)
        self.assertEqual(q_res_2.recall_at[1], 0.5)
        self.assertEqual(q_res_2.recall_at[3], 0.5)
        self.assertEqual(q_res_2.recall_at[5], 0.5)
