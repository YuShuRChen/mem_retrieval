import unittest
import tempfile
import shutil
from pathlib import Path
from datetime import date

from src.benchmarks.contracts import (
    BenchmarkCase,
    BenchmarkInteraction,
    BenchmarkQuery,
    RelevanceAnnotation,
)
from src.evaluations.evaluation.protocols import RawRetrievedItem
from src.evaluations.evaluation.runner import (
    BenchmarkEvaluationRunner,
    EvaluationConfig,
)
from tests.evaluations.benchmarking.test_evaluation_runner import FakeAdapter, FakeRetriever


class TestRealFilesystemIntegration(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.case_dir = self.temp_dir / "case-lme-001"
        self.case_dir.mkdir()

        # Create temporary note files in case-lme-001 directory
        (self.case_dir / "2026-07-21-001-notes.md").write_text("Hello note 1", encoding="utf-8")
        (self.case_dir / "2026-07-21-002-notes.md").write_text("Hello note 2", encoding="utf-8")
        (self.case_dir / "ontology.md").write_text("Ontology content", encoding="utf-8")

        self.case = BenchmarkCase(
            benchmark="fake_bench",
            case_id="case-lme-001",
            display_name="Case LME 001",
            interactions=(
                BenchmarkInteraction(
                    interaction_id="i1",
                    source_id="session-a",
                    user_text="",
                    assistant_text="",
                    occurred_at=date(2026, 7, 21),
                    note_date=date(2026, 7, 21),
                    session_id="session-a",
                    note_ordinal=1
                ),
                BenchmarkInteraction(
                    interaction_id="i2",
                    source_id="session-b",
                    user_text="",
                    assistant_text="",
                    occurred_at=date(2026, 7, 21),
                    note_date=date(2026, 7, 21),
                    session_id="session-b",
                    note_ordinal=2
                ),
            )
        )

        self.query = BenchmarkQuery(
            benchmark="fake_bench",
            query_id="q1",
            case_id="case-lme-001",
            question="What is note 1?",
            gold_answer="A",
            relevance=RelevanceAnnotation(
                evidence_ids=("session-a",),
                source_ids=("session-a",)
            )
        )

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    def test_filesystem_materialization_and_evaluation(self):
        retriever = FakeRetriever([
            RawRetrievedItem(filename="2026-07-21-001-notes.md", score=0.95),
            RawRetrievedItem(filename="2026-07-21-002-notes.md", score=0.85),
            RawRetrievedItem(filename="ontology.md", score=0.50), # Should be excluded/resolve to None
        ])
        adapter = FakeAdapter(relevance_map={"session-a": True}, gold_count=1)

        runner = BenchmarkEvaluationRunner(
            adapter=adapter,
            retriever_factory=lambda case_dir: retriever,
            config=EvaluationConfig(retrieval_depth=3)
        )

        res = runner.evaluate_case(case=self.case, queries=[self.query], case_dir=self.case_dir).queries[0]

        # Verify correct number of retrieved notes (excluding ontology since resolve_filename returns None -> doesn't load it?
        # Wait: resolve_filename returns None, but materialize_retrieved_note resolves the path, resolves source ID to None,
        # and returns a RetrievedNote with source_id=None!
        # So we should have 3 retrieved notes!
        self.assertEqual(len(res.retrieved_notes), 3)

        # Note 1 check
        n1 = res.retrieved_notes[0]
        self.assertEqual(n1.filename, "2026-07-21-001-notes.md")
        self.assertEqual(n1.text, "Hello note 1")
        self.assertEqual(n1.score, 0.95)
        self.assertEqual(n1.source_id, "session-a")
        self.assertEqual(n1.metadata["interaction_id"], "i1")
        self.assertEqual(n1.metadata["session_id"], "session-a")
        self.assertEqual(n1.rank, 1)

        # Note 2 check
        n2 = res.retrieved_notes[1]
        self.assertEqual(n2.filename, "2026-07-21-002-notes.md")
        self.assertEqual(n2.text, "Hello note 2")
        self.assertEqual(n2.score, 0.85)
        self.assertEqual(n2.source_id, "session-b")
        self.assertEqual(n2.rank, 2)

        # Ontology check (unresolved)
        n3 = res.retrieved_notes[2]
        self.assertEqual(n3.filename, "ontology.md")
        self.assertEqual(n3.text, "Ontology content")
        self.assertIsNone(n3.source_id)

        # MRR should be 1.0 (since Rank 1 is relevant)
        self.assertEqual(res.reciprocal_rank, 1.0)
        self.assertEqual(res.hit_at[1], 1.0)
        self.assertEqual(res.recall_at[1], 1.0)
