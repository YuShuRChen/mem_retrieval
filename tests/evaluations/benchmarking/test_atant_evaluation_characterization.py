import unittest
from pathlib import Path

from src.evaluations.benchmarks.atant import AtantAdapter
from src.evaluations.benchmarking.evaluation_runner import (
    BenchmarkEvaluationRunner,
    EvaluationConfig,
)
from src.evaluations.benchmarking.evaluation_protocols import RawRetrievedItem
from tests.evaluations.benchmarking.test_evaluation_runner import FakeRetriever


class TestAtantEvaluationCharacterization(unittest.TestCase):
    def setUp(self):
        self.repo_root = Path(__file__).resolve().parent.parent.parent.parent
        self.fixture_path = self.repo_root / "tests/fixtures/benchmarks/atant/minimal.jsonl"
        self.legacy_case_dir = self.repo_root / "tests/fixtures/benchmarks/atant/expected_ingestion/story_1"
        self.four_pass_case_dir = self.repo_root / "tests/fixtures/benchmarks/atant/expected_four_pass_ingestion/001_core_story"
        self.adapter = AtantAdapter()

    def test_atant_relevance_characterization(self):
        cases = self.adapter.load_cases(self.fixture_path, split="core")
        queries = self.adapter.load_queries(self.fixture_path, split="core")

        self.assertEqual(len(cases), 1)
        self.assertEqual(len(queries), 2)

        # Let's test relevance on legacy files
        # Query 1 (chess starting date): expects "hobby", "playing chess", etc.
        retriever_legacy = FakeRetriever([
            RawRetrievedItem(filename="2026-01-05-001-chess-07d72d.md", score=0.99),
            RawRetrievedItem(filename="2026-01-13-001-bob-chess-eac319.md", score=0.95),
        ])

        runner_legacy = BenchmarkEvaluationRunner(
            adapter=self.adapter,
            retriever_factory=lambda case_dir: retriever_legacy,
            config=EvaluationConfig(
                retrieval_depth=5,
                deduplicate_by_source_id=False,  # ATANT has no session deduplication
            )
        )

        res_legacy = runner_legacy.evaluate_case(
            case=cases[0],
            queries=[queries[1]],
            case_dir=self.legacy_case_dir
        ).queries[0]

        # Verify relevance and MRR
        # Rank 1 note does not contain Bob
        self.assertFalse(res_legacy.relevance_flags[0])
        # Rank 2 note contains Bob
        self.assertTrue(res_legacy.relevance_flags[1])
        
        self.assertEqual(res_legacy.reciprocal_rank, 0.5)
        # ATANT recall is None because gold relevance count is None
        self.assertIsNone(res_legacy.recall_at[1])

        # Let's test the same queries on four-pass notes
        retriever_four_pass = FakeRetriever([
            RawRetrievedItem(filename="2026-01-05-001-chess-07d72d.md", score=0.99),
            RawRetrievedItem(filename="2026-01-13-001-bob-chess-eac319.md", score=0.95),
        ])

        runner_four_pass = BenchmarkEvaluationRunner(
            adapter=self.adapter,
            retriever_factory=lambda case_dir: retriever_four_pass,
            config=EvaluationConfig(retrieval_depth=5)
        )

        res_four_pass = runner_four_pass.evaluate_case(
            case=cases[0],
            queries=[queries[1]],
            case_dir=self.four_pass_case_dir
        ).queries[0]

        self.assertFalse(res_four_pass.relevance_flags[0])
        self.assertTrue(res_four_pass.relevance_flags[1])
        self.assertEqual(res_four_pass.reciprocal_rank, 0.5)
        self.assertIsNone(res_four_pass.recall_at[1])
