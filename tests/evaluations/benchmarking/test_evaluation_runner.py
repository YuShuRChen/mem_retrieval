import unittest
import tempfile
import shutil
from pathlib import Path
from datetime import date

from src.evaluations.benchmarking.adapter import BenchmarkAdapter
from src.evaluations.benchmarking.contracts import (
    BenchmarkCase,
    BenchmarkInteraction,
    BenchmarkQuery,
    RetrievedNote,
    RelevanceAnnotation,
)
from src.evaluations.benchmarking.evaluation_protocols import RawRetrievedItem
from src.evaluations.benchmarking.evaluation_runner import (
    BenchmarkEvaluationRunner,
    EvaluationConfig,
)
from src.evaluations.benchmarking.answer_metrics import DefaultAnswerScorer


class FakeRetriever:
    def __init__(self, results=None, should_raise=False):
        self.queries_run = []
        self.results = results or []
        self.should_raise = should_raise

    def search(self, query: str, *, depth: int):
        self.queries_run.append((query, depth))
        if self.should_raise:
            raise RuntimeError("Fake retrieval error")
        return self.results


class FakeAnswerGenerator:
    def __init__(self, answer="A fake answer", should_raise=False):
        self.calls = []
        self.answer = answer
        self.should_raise = should_raise

    def generate(self, *, query, retrieved_notes):
        self.calls.append((query, retrieved_notes))
        if self.should_raise:
            raise RuntimeError("Fake generation error")
        return self.answer


class FakeAdapter(BenchmarkAdapter):
    def __init__(self, name="fake_bench", relevance_map=None, gold_count=1):
        self.name = name
        self.relevance_map = relevance_map or {}
        self.gold_count = gold_count
        self.relevance_calls = []

    def load_cases(self, dataset_path, **kwargs):
        return []

    def load_queries(self, dataset_path, **kwargs):
        return []

    def output_case_name(self, case) -> str:
        return f"000_{case.case_id}"

    def is_relevant(self, query, note) -> bool:
        self.relevance_calls.append((query, note))
        # Default behavior: match by source_id or filename
        key = note.source_id if note.source_id is not None else note.filename
        return self.relevance_map.get(key, False)

    def gold_relevance_count(self, query) -> int | None:
        return self.gold_count

    def result_metadata(self, query) -> dict:
        return {"adapter_meta": "yes"}


class TestEvaluationRunner(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.case_dir = self.temp_dir / "case_dir"
        self.case_dir.mkdir()
        # Create some note files for materialization
        (self.case_dir / "2023-01-01-001-a.md").write_text("content a", encoding="utf-8")
        (self.case_dir / "2023-01-01-002-b.md").write_text("content b", encoding="utf-8")

        self.case = BenchmarkCase(
            benchmark="fake_bench",
            case_id="case-1",
            display_name="Case 1",
            interactions=(
                BenchmarkInteraction(
                    interaction_id="i1",
                    source_id="session-a",
                    user_text="",
                    assistant_text="",
                    occurred_at=date(2023, 1, 1),
                    note_date=date(2023, 1, 1),
                    session_id="session-a",
                    note_ordinal=1
                ),
                BenchmarkInteraction(
                    interaction_id="i2",
                    source_id="session-b",
                    user_text="",
                    assistant_text="",
                    occurred_at=date(2023, 1, 1),
                    note_date=date(2023, 1, 1),
                    session_id="session-b",
                    note_ordinal=2
                ),
            )
        )

        self.query = BenchmarkQuery(
            benchmark="fake_bench",
            query_id="q1",
            case_id="case-1",
            question="Where is a?",
            gold_answer="A",
            relevance=RelevanceAnnotation(
                evidence_ids=("session-a",),
                source_ids=("session-a",)
            )
        )

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    def test_successful_retrieval_only(self):
        retriever = FakeRetriever([
            RawRetrievedItem(filename="2023-01-01-001-a.md", score=0.9),
            RawRetrievedItem(filename="2023-01-01-002-b.md", score=0.8),
        ])
        adapter = FakeAdapter(relevance_map={"session-a": True})
        
        runner = BenchmarkEvaluationRunner(
            adapter=adapter,
            retriever_factory=lambda case_dir: retriever,
            config=EvaluationConfig(retrieval_depth=5, error_policy="raise")
        )

        # Build index and retrieve
        source_index = runner.evaluate_case(case=self.case, queries=[self.query], case_dir=self.case_dir)
        
        self.assertEqual(len(source_index.queries), 1)
        res = source_index.queries[0]

        self.assertEqual(res.reciprocal_rank, 1.0)
        self.assertEqual(res.hit_at[1], 1.0)
        self.assertEqual(res.recall_at[1], 1.0)
        self.assertIsNone(res.answer_f1)
        self.assertEqual(res.predicted_answer, "")

    def test_successful_retrieval_and_answer(self):
        retriever = FakeRetriever([
            RawRetrievedItem(filename="2023-01-01-001-a.md", score=0.9),
        ])
        adapter = FakeAdapter(relevance_map={"session-a": True})
        gen = FakeAnswerGenerator("A")
        scorer = DefaultAnswerScorer()

        runner = BenchmarkEvaluationRunner(
            adapter=adapter,
            retriever_factory=lambda case_dir: retriever,
            answer_generator=gen,
            answer_scorer=scorer,
            config=EvaluationConfig(retrieval_depth=5, answer_context_limit=1)
        )

        from src.evaluations.benchmarking.note_index import build_note_source_index
        source_index = build_note_source_index(self.case)
        res = runner.evaluate_query(
            case=self.case,
            query=self.query,
            case_dir=self.case_dir,
            source_index=source_index,
            retriever=retriever
        )
        # Verify generation and scoring
        self.assertEqual(res.predicted_answer, "A")
        self.assertEqual(res.answer_exact_match, 1.0)
        self.assertEqual(res.answer_f1, 1.0)
        self.assertEqual(len(gen.calls), 1)
        self.assertEqual(gen.calls[0][1][0].filename, "2023-01-01-001-a.md")

    def test_longmemeval_style_deduplication(self):
        # Two retrieved note files mapped to the SAME session source_id
        # We also create a third note
        (self.case_dir / "2023-01-01-003-a.md").write_text("another content a", encoding="utf-8")
        
        # Modify case to have i1 and i2 point to session-a
        case_dup = BenchmarkCase(
            benchmark="fake_bench",
            case_id="case-1",
            display_name="Case 1",
            interactions=(
                BenchmarkInteraction(
                    interaction_id="i1",
                    source_id="session-a",
                    user_text="",
                    assistant_text="",
                    occurred_at=date(2023, 1, 1),
                    note_date=date(2023, 1, 1),
                    session_id="session-a",
                    note_ordinal=1
                ),
                BenchmarkInteraction(
                    interaction_id="i2",
                    source_id="session-a",
                    user_text="",
                    assistant_text="",
                    occurred_at=date(2023, 1, 1),
                    note_date=date(2023, 1, 1),
                    session_id="session-a",
                    note_ordinal=2
                ),
                BenchmarkInteraction(
                    interaction_id="i3",
                    source_id="session-b",
                    user_text="",
                    assistant_text="",
                    occurred_at=date(2023, 1, 1),
                    note_date=date(2023, 1, 1),
                    session_id="session-b",
                    note_ordinal=3
                ),
            )
        )

        retriever = FakeRetriever([
            RawRetrievedItem(filename="2023-01-01-001-a.md", score=0.9),
            RawRetrievedItem(filename="2023-01-01-002-b.md", score=0.8), # points to session-a too
            RawRetrievedItem(filename="2023-01-01-003-a.md", score=0.7), # points to session-b
        ])
        
        adapter = FakeAdapter(relevance_map={"session-b": True}, gold_count=1)

        runner = BenchmarkEvaluationRunner(
            adapter=adapter,
            retriever_factory=lambda case_dir: retriever,
            config=EvaluationConfig(
                retrieval_depth=10,
                deduplicate_by_source_id=True,
                metric_cutoffs=(1, 2, 5)
            )
        )

        res = runner.evaluate_case(case=case_dup, queries=[self.query], case_dir=self.case_dir).queries[0]
        
        # Deduplication should collapse raw items 0 and 1 because both have source_id "session-a"
        # So we should be left with 2 notes: Rank 1 (session-a) and Rank 2 (session-b)
        self.assertEqual(len(res.retrieved_notes), 2)
        self.assertEqual(res.retrieved_notes[0].source_id, "session-a")
        self.assertEqual(res.retrieved_notes[0].rank, 1)
        self.assertEqual(res.retrieved_notes[1].source_id, "session-b")
        self.assertEqual(res.retrieved_notes[1].rank, 2)
        
        # Relevance flag for Rank 2 (session-b) is True. So reciprocal rank is 0.5
        self.assertEqual(res.reciprocal_rank, 0.5)

    def test_missing_file_policies(self):
        retriever = FakeRetriever([
            RawRetrievedItem(filename="missing_file.md", score=0.9),
        ])
        adapter = FakeAdapter()

        # 1. Skip policy: ignores the missing file
        runner_skip = BenchmarkEvaluationRunner(
            adapter=adapter,
            retriever_factory=lambda case_dir: retriever,
            config=EvaluationConfig(missing_file_policy="skip")
        )
        res_skip = runner_skip.evaluate_case(case=self.case, queries=[self.query], case_dir=self.case_dir).queries[0]
        self.assertEqual(len(res_skip.retrieved_notes), 0)
        self.assertIsNone(res_skip.error)

        # 2. Strict policy: raises FileNotFoundError
        runner_strict = BenchmarkEvaluationRunner(
            adapter=adapter,
            retriever_factory=lambda case_dir: retriever,
            config=EvaluationConfig(missing_file_policy="strict", error_policy="raise")
        )
        with self.assertRaises(FileNotFoundError):
            runner_strict.evaluate_case(case=self.case, queries=[self.query], case_dir=self.case_dir)

        # 3. Record policy: catches exception and stores error message
        runner_record = BenchmarkEvaluationRunner(
            adapter=adapter,
            retriever_factory=lambda case_dir: retriever,
            config=EvaluationConfig(missing_file_policy="record", error_policy="record")
        )
        res_record = runner_record.evaluate_case(case=self.case, queries=[self.query], case_dir=self.case_dir).queries[0]
        self.assertIsNotNone(res_record.error)
        self.assertIn("FileNotFoundError", res_record.error)

    def test_query_mismatches(self):
        adapter = FakeAdapter()
        runner = BenchmarkEvaluationRunner(
            adapter=adapter,
            retriever_factory=lambda case_dir: FakeRetriever()
        )
        # Query benchmark mismatch
        q_bad_bench = BenchmarkQuery(benchmark="wrong", query_id="q", case_id="case-1", question="q", gold_answer="a")
        with self.assertRaises(ValueError):
            runner.evaluate_query(
                case=self.case,
                query=q_bad_bench,
                case_dir=self.case_dir,
                source_index=None,
                retriever=None
            )

    def test_input_immutability(self):
        retriever = FakeRetriever([
            RawRetrievedItem(filename="2023-01-01-001-a.md", score=0.9),
        ])
        adapter = FakeAdapter()
        runner = BenchmarkEvaluationRunner(
            adapter=adapter,
            retriever_factory=lambda case_dir: retriever,
        )
        
        # Capture raw lengths/ids
        orig_interactions_len = len(self.case.interactions)
        
        runner.evaluate_case(case=self.case, queries=[self.query], case_dir=self.case_dir)
        
        self.assertEqual(len(self.case.interactions), orig_interactions_len)
        self.assertEqual(self.query.case_id, "case-1")

    def test_evaluation_modules_dependency_boundaries(self):
        # 45. Verify evaluation runner and other evaluation modules do not import forbidden concrete modules
        import ast
        
        modules = [
            "evaluation_runner.py",
            "evaluation_protocols.py",
            "note_index.py",
            "retrieval_metrics.py",
            "answer_metrics.py"
        ]
        
        forbidden = {
            "src.evaluations.benchmarks.longmemeval",
            "src.evaluations.benchmarks.atant",
            "src.evaluations.benchmarks.locomo",
            "src.evaluations.offline_eval",
            "src.methods.tag_graph.graph",
            "src.methods.adaptive_graph.graph",
            "src.methods.openclaw",
            "src.llm.gemini",
            "src.llm.openai",
        }
        
        dir_path = Path(__file__).resolve().parent.parent.parent.parent / "src/evaluations/benchmarking"
        
        for m in modules:
            file_path = dir_path / m
            self.assertTrue(file_path.exists(), f"{m} not found")
            with open(file_path, "r", encoding="utf-8") as f:
                tree = ast.parse(f.read())
                
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        for fb in forbidden:
                            self.assertFalse(alias.name.startswith(fb), f"{m} imports forbidden module: {alias.name}")
                elif isinstance(node, ast.ImportFrom):
                    if node.module:
                        for fb in forbidden:
                            self.assertFalse(node.module.startswith(fb), f"{m} imports forbidden module: {node.module}")

