import unittest
from pathlib import Path

from src.evaluations.benchmarking.contracts import BenchmarkCase, BenchmarkQuery, RelevanceAnnotation
from src.evaluations.benchmarks.locomo import LocomoAdapter

class TestLocomoEvidenceResolution(unittest.TestCase):
    def setUp(self):
        self.repo_root = Path(__file__).resolve().parent.parent.parent.parent
        self.fixture_path = self.repo_root / "tests/fixtures/benchmarks/locomo/minimal.json"
        self.adapter = LocomoAdapter()

    def test_evidence_resolution_and_indexing(self):
        cases = self.adapter.load_cases(self.fixture_path)
        queries = self.adapter.load_queries(self.fixture_path)

        self.assertEqual(len(cases), 1)
        case = cases[0]

        # Build evidence index mapping dia_id -> interaction
        evidence_index = {inter.source_id: inter for inter in case.interactions}

        for query in queries:
            for ev_id in query.relevance.evidence_ids:
                # Assert that every evidence ID maps to a canonical interaction
                self.assertIn(
                    ev_id,
                    evidence_index,
                    f"Query {query.query_id} has unresolved evidence ID reference: {ev_id}"
                )
                
                # Check visual-caption / multimodal evidence references
                interaction = evidence_index[ev_id]
                if interaction.metadata.get("multimodal"):
                    self.assertTrue(interaction.metadata["multimodal"])
                    self.assertIn("blip_caption", interaction.metadata)

    def test_missing_and_duplicate_evidence_handling(self):
        # Build custom query with unresolved/missing evidence ID
        unresolved_query = BenchmarkQuery(
            benchmark="locomo",
            query_id="q_unresolved",
            case_id="conv-30",
            question="Where was Gina?",
            gold_answer="clothing store",
            question_type="multimodal",
            relevance=RelevanceAnnotation(
                evidence_ids=("D3:99",),  # D3:99 does not exist in minimal.json
                source_ids=("D3:99",)
            ),
            metadata={}
        )

        cases = self.adapter.load_cases(self.fixture_path)
        case = cases[0]
        evidence_index = {inter.source_id: inter for inter in case.interactions}

        # Assert unresolved ID is not found in the index
        for ev_id in unresolved_query.relevance.evidence_ids:
            self.assertNotIn(ev_id, evidence_index)
