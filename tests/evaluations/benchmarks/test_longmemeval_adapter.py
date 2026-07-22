import unittest
import json
import tempfile
import shutil
from pathlib import Path
from datetime import date, datetime

from src.evaluations.benchmarking.adapter import BenchmarkAdapter
from src.evaluations.benchmarking.registry import (
    register_adapter,
    get_adapter,
    has_adapter,
    clear_registry,
    available_adapters,
)
from src.evaluations.benchmarking.contracts import (
    BenchmarkCase,
    BenchmarkQuery,
    RetrievedNote,
)
from src.evaluations.benchmarks.longmemeval import (
    LongMemEvalAdapter,
    _parse_session_date,
    _parse_session_datetime,
)
from src.evaluations.benchmarking.errors import (
    BenchmarkDataError,
    UnsupportedBenchmarkOperation,
)

class TestLongMemEvalAdapter(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.fixture_path = Path(__file__).resolve().parent.parent.parent / "fixtures/benchmarks/longmemeval/minimal.json"
        clear_registry()

    def tearDown(self):
        shutil.rmtree(self.temp_dir)
        clear_registry()

    def test_protocol_and_identity(self):
        adapter = LongMemEvalAdapter()
        self.assertTrue(isinstance(adapter, BenchmarkAdapter))
        self.assertEqual(adapter.name, "longmemeval")
        
        # Verify import did not automatically register
        self.assertFalse(has_adapter("longmemeval"))
        
        # Verify explicit registration succeeds
        register_adapter(adapter)
        self.assertTrue(has_adapter("longmemeval"))
        self.assertEqual(get_adapter("longmemeval"), adapter)

    def test_dataset_loading(self):
        adapter = LongMemEvalAdapter()
        
        # Correct case count
        cases = adapter.load_cases(self.fixture_path)
        self.assertEqual(len(cases), 2)
        self.assertEqual(cases[0].case_id, "case-lme-001")
        self.assertEqual(cases[1].case_id, "case-lme-002")
        
        # Limit behavior (first N in source order)
        cases_limit_1 = adapter.load_cases(self.fixture_path, limit=1)
        self.assertEqual(len(cases_limit_1), 1)
        self.assertEqual(cases_limit_1[0].case_id, "case-lme-001")
        
        # Zero limit
        self.assertEqual(adapter.load_cases(self.fixture_path, limit=0), [])
        
        # Negative limit raises ValueError
        with self.assertRaises(ValueError):
            adapter.load_cases(self.fixture_path, limit=-1)
            
        # Missing file
        with self.assertRaises(FileNotFoundError):
            adapter.load_cases(self.temp_dir / "missing.json")
            
        # Invalid JSON
        bad_json = self.temp_dir / "bad.json"
        bad_json.write_text("invalid json", encoding="utf-8")
        with self.assertRaises(BenchmarkDataError):
            adapter.load_cases(bad_json)
            
        # Invalid root shape
        bad_root = self.temp_dir / "bad_root.json"
        bad_root.write_text('{"a": 1}', encoding="utf-8")
        with self.assertRaises(BenchmarkDataError):
            adapter.load_cases(bad_root)

    def test_session_alignment(self):
        adapter = LongMemEvalAdapter()
        
        # Test mismatched lists alignment (padding behavior)
        mismatched_data = [
            {
                "question_id": "case-mismatch",
                "haystack_session_ids": ["s1"],
                # dates and haystack_sessions are missing or shorter
                "haystack_dates": [],
                "haystack_sessions": []
            }
        ]
        test_file = self.temp_dir / "mismatch.json"
        test_file.write_text(json.dumps(mismatched_data), encoding="utf-8")
        
        # Under alignment padding: dates gets padded with "", sessions with []
        # Since date is unparseable (""), date parsing will raise ValueError
        with self.assertRaises(ValueError) as ctx:
            adapter.load_cases(test_file)
        self.assertIn("Could not parse date '' for session s1", str(ctx.exception))

    def test_session_ordering(self):
        adapter = LongMemEvalAdapter()
        
        # Out-of-order date/time sessions
        sorting_data = [
            {
                "question_id": "case-sort",
                "haystack_session_ids": ["s1", "s2", "s3"],
                "haystack_dates": [
                    "2026/07/21 (Tue) 15:00",
                    "2026/07/21 (Tue) 14:00",
                    "2026/07/21 (Tue) 14:00"  # Tie in datetime
                ],
                "haystack_sessions": [
                    [{"role": "user", "content": "Msg 1"}],
                    [{"role": "user", "content": "Msg 2"}],
                    [{"role": "user", "content": "Msg 3"}]
                ]
            }
        ]
        test_file = self.temp_dir / "sort.json"
        test_file.write_text(json.dumps(sorting_data), encoding="utf-8")
        
        cases = adapter.load_cases(test_file)
        self.assertEqual(len(cases), 1)
        interactions = cases[0].interactions
        
        # Chronological sort: s2 (14:00) first, then s3 (14:00, tie broken by original index), then s1 (15:00)
        self.assertEqual(interactions[0].source_id, "s2")
        self.assertEqual(interactions[1].source_id, "s3")
        self.assertEqual(interactions[2].source_id, "s1")

    def test_message_pairing(self):
        adapter = LongMemEvalAdapter()
        
        pairing_data = [
            {
                "question_id": "case-pair",
                "haystack_session_ids": ["s1"],
                "haystack_dates": ["2026/07/21 (Tue) 14:00"],
                "haystack_sessions": [
                    [
                        {"role": "user", "content": "Hello"},
                        {"role": "assistant", "content": "Hi"},
                        {"role": "user", "content": ""},  # Empty user text (should be skipped)
                        {"role": "assistant", "content": "Hello?"},
                        {"role": "user", "content": "End"} # Odd final turn (should have empty assistant_text)
                    ]
                ]
            }
        ]
        test_file = self.temp_dir / "pair.json"
        test_file.write_text(json.dumps(pairing_data), encoding="utf-8")
        
        cases = adapter.load_cases(test_file)
        interactions = cases[0].interactions
        
        # Only non-empty user turns are processed
        self.assertEqual(len(interactions), 2)
        
        # Turn 1
        self.assertEqual(interactions[0].interaction_id, "s1:turn-001")
        self.assertEqual(interactions[0].user_text, "Hello")
        self.assertEqual(interactions[0].assistant_text, "Hi")
        self.assertEqual(interactions[0].metadata["turn_num"], 1)
        
        # Empty user turn is index 2, so it skips, but increments day counter!
        # Turn 3 (index 3 user-assistant pair, original_turn_index = 4)
        self.assertEqual(interactions[1].interaction_id, "s1:turn-003")
        self.assertEqual(interactions[1].user_text, "End")
        self.assertEqual(interactions[1].assistant_text, "")
        self.assertEqual(interactions[1].metadata["turn_num"], 3) # day counter was incremented to 3!

    def test_queries(self):
        adapter = LongMemEvalAdapter()
        
        queries = adapter.load_queries(self.fixture_path)
        self.assertEqual(len(queries), 2)
        
        # LME query attributes
        query = queries[0]
        self.assertEqual(query.benchmark, "longmemeval")
        self.assertEqual(query.query_id, "case-lme-001")
        self.assertEqual(query.case_id, "case-lme-001")
        self.assertIn("Tesla", query.question)
        self.assertEqual(query.gold_answer, "The Tesla is blue and Jon is planning to visit Seattle.")
        self.assertEqual(query.question_type, "multi-session-user")
        self.assertEqual(query.relevance.source_ids, ("session-a", "session-b"))

    def test_split_behavior(self):
        adapter = LongMemEvalAdapter()
        
        # split=None and split="all" should succeed
        self.assertIsNotNone(adapter.load_cases(self.fixture_path, split=None))
        self.assertIsNotNone(adapter.load_cases(self.fixture_path, split="all"))
        
        # Other splits raise UnsupportedBenchmarkOperation
        with self.assertRaises(UnsupportedBenchmarkOperation):
            adapter.load_cases(self.fixture_path, split="core")

    def test_relevance_and_gold_relevance_count(self):
        adapter = LongMemEvalAdapter()
        
        query = adapter.load_queries(self.fixture_path)[0]
        
        # Matching source
        note_match = RetrievedNote(filename="a.md", path=Path("a.md"), rank=1, score=0.9, text="", source_id="session-a")
        self.assertTrue(adapter.is_relevant(query, note_match))
        
        # Non-matching source
        note_miss = RetrievedNote(filename="c.md", path=Path("c.md"), rank=2, score=0.8, text="", source_id="session-c")
        self.assertFalse(adapter.is_relevant(query, note_miss))
        
        # Unresolved note source (None)
        note_unresolved = RetrievedNote(filename="x.md", path=Path("x.md"), rank=3, score=0.5, text="", source_id=None)
        self.assertFalse(adapter.is_relevant(query, note_unresolved))
        
        # Gold relevance count (unique Gold source IDs)
        self.assertEqual(adapter.gold_relevance_count(query), 2)

    def test_result_metadata(self):
        adapter = LongMemEvalAdapter()
        query = adapter.load_queries(self.fixture_path)[0]
        
        meta = adapter.result_metadata(query)
        self.assertEqual(meta.get("question_category"), "multi-session")
        
        query_multi = adapter.load_queries(self.fixture_path)[1]
        meta_multi = adapter.result_metadata(query_multi)
        self.assertEqual(meta_multi.get("question_category"), "single-session")

    def test_output_naming(self):
        adapter = LongMemEvalAdapter()
        case = adapter.load_cases(self.fixture_path)[0]
        self.assertEqual(adapter.output_case_name(case), "case-lme-001")
