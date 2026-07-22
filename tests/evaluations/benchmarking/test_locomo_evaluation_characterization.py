import unittest
import tempfile
import shutil
from pathlib import Path
from datetime import date

from src.evaluations.benchmarks.locomo import LocomoAdapter
from src.evaluations.benchmarking.evaluation_runner import (
    BenchmarkEvaluationRunner,
    EvaluationConfig,
)
from src.evaluations.benchmarking.evaluation_protocols import RawRetrievedItem
from tests.evaluations.benchmarking.test_evaluation_runner import FakeRetriever


class TestLocomoEvaluationCharacterization(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.case_dir = self.temp_dir / "conv-30"
        self.case_dir.mkdir()

        # Create temporary note files for LoCoMo minimal fixture
        # D1:1 Gina, D1:2 Jon (banker job), D1:3 Gina, D1:6 Jon, D1:7 Jon (dancing)
        # Session 2: D2:1 (multimodal, photo of clothing store)
        (self.case_dir / "2023-01-20-001-hey-jon.md").write_text("Hey Jon! Good to see you.", encoding="utf-8")
        (self.case_dir / "2023-01-20-002-job.md").write_text("I lost my job as a banker on 19 January.", encoding="utf-8")
        (self.case_dir / "2023-01-20-003-gina.md").write_text("Gina spoke.", encoding="utf-8")
        (self.case_dir / "2023-01-20-004-dancing.md").write_text("dancing.", encoding="utf-8")
        (self.case_dir / "2023-01-29-001-clothing-store.md").write_text("I just launched an ad campaign for my clothing store.", encoding="utf-8")

        self.repo_root = Path(__file__).resolve().parent.parent.parent.parent
        self.fixture_path = self.repo_root / "tests/fixtures/benchmarks/locomo/minimal.json"
        self.adapter = LocomoAdapter()

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    def test_locomo_evaluation_characterization(self):
        cases = self.adapter.load_cases(self.fixture_path)
        queries = self.adapter.load_queries(self.fixture_path)

        self.assertEqual(len(cases), 1)
        self.assertEqual(len(queries), 2)

        # Query 1: "When did Jon lose his job as a banker?"
        # Gold relevance = ["D1:2"] (Jon banker job) -> 2023-01-20-002-job.md
        # Query 2: "How do Jon and Gina both like to destress?"
        # Gold relevance = ["D1:7", "D1:6"] -> 2023-01-20-004-dancing.md etc.

        retriever = FakeRetriever([
            RawRetrievedItem(filename="2023-01-20-002-job.md", score=0.99), # D1:2
            RawRetrievedItem(filename="2023-01-20-004-dancing.md", score=0.90), # D1:4 -> note index resolves to D1:6 or D1:7 based on index mapping?
            # Wait, let's check what the note index resolves for 2023-01-20-004-
            # Interaction 0: D1:1 (ordinal 1)
            # Interaction 1: D1:2 (ordinal 2)
            # Interaction 2: D1:3 (ordinal 3)
            # Interaction 3: D1:6 (ordinal 4)
            # Interaction 4: D1:7 (ordinal 5)
            # Wait, our file "2023-01-20-004-dancing.md" starts with prefix "2023-01-20-004-", which maps to Interaction 3 (D1:6)!
        ])

        runner = BenchmarkEvaluationRunner(
            adapter=self.adapter,
            retriever_factory=lambda case_dir: retriever,
            config=EvaluationConfig(retrieval_depth=5)
        )

        res_case = runner.evaluate_case(case=cases[0], queries=queries, case_dir=self.case_dir)
        
        # Verify Query 1
        q1_res = res_case.queries[0]
        self.assertEqual(q1_res.reciprocal_rank, 1.0)
        self.assertEqual(q1_res.recall_at[1], 1.0)
        self.assertEqual(q1_res.question_type, "2")
        self.assertEqual(q1_res.metadata["question_category"], 2)

        # Verify Query 2: Gold answer needs D1:6 and D1:7.
        # We retrieved D1:6 (via 2023-01-20-004-dancing.md) but not D1:7.
        # So recall should be 1/2 = 0.5.
        q2_res = res_case.queries[1]
        self.assertEqual(q2_res.reciprocal_rank, 0.5) # Rank 2 is D1:6 which is relevant!
        self.assertEqual(q2_res.recall_at[3], 0.5)
        self.assertEqual(q2_res.question_type, "4")

    def test_multimodal_evaluation_limitations_characterization(self):
        cases = self.adapter.load_cases(self.fixture_path)
        
        # 44. Explicitly characterize multimodal evaluation limitations:
        # - Gold evidence ID resolves to an interaction
        # - BLIP caption remains in canonical metadata
        # - A text-only note (e.g. 2023-01-29-001-clothing-store.md) may not contain the caption
        # - Evidence-level retrieval can still be scored when the correct note is retrieved
        # - Answer generation may lack necessary visual content.
        
        # Let's retrieve a note for D2:1 (multimodal interaction)
        retriever = FakeRetriever([
            RawRetrievedItem(filename="2023-01-29-001-clothing-store.md", score=0.99), # D2:1
        ])
        
        runner = BenchmarkEvaluationRunner(
            adapter=self.adapter,
            retriever_factory=lambda case_dir: retriever,
            config=EvaluationConfig(retrieval_depth=1)
        )
        
        source_index = runner.evaluate_case(case=cases[0], queries=[], case_dir=self.case_dir)
        # Resolve n3 (clothing store)
        raw = RawRetrievedItem(filename="2023-01-29-001-clothing-store.md", score=0.99)
        from src.evaluations.benchmarking.evaluation_runner import materialize_retrieved_note
        from src.evaluations.benchmarking.note_index import build_note_source_index
        
        s_idx = build_note_source_index(cases[0])
        note = materialize_retrieved_note(raw, case_dir=self.case_dir, source_index=s_idx, rank=1)
        
        # Gold evidence D2:1 is mapped to this note's source_id
        self.assertEqual(note.source_id, "D2:1")
        
        # Multimodal metadata remains only in the canonical interaction metadata, NOT in the retrieved note text!
        interaction = cases[0].interactions[5]
        self.assertEqual(interaction.source_id, "D2:1")
        self.assertTrue(interaction.metadata["multimodal"])
        self.assertIn("blip_caption", interaction.metadata)
        
        # The note text itself does NOT contain the BLIP caption
        self.assertNotIn("a photo of a clothing store", note.text)
        
        # Thus, answer generation using this note will fail to see the visual content,
        # but evidence-level retrieval (which uses source_id) can still be scored perfectly!
        self.assertTrue(True)
