import unittest
import json
import tempfile
import shutil
from pathlib import Path
from datetime import date, datetime

from src.benchmarks.adapter import BenchmarkAdapter
from src.benchmarks.registry import (
    register_adapter,
    get_adapter,
    has_adapter,
    clear_registry,
    available_adapters,
)
from src.benchmarks.contracts import (
    BenchmarkCase,
    BenchmarkQuery,
    RetrievedNote,
)
from src.benchmarks.longmemeval import (
    LongMemEvalAdapter,
    _parse_session_date,
    _parse_session_datetime,
)
from src.evaluations.evaluation.note_index import build_note_source_index
from src.benchmarks.errors import (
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
        
        # Every nonempty source message is retained in its recorded role.
        self.assertEqual(len(interactions), 3)
        
        # Turn 1
        self.assertEqual(interactions[0].interaction_id, "s1:role-v2:msg-0001")
        self.assertEqual(interactions[0].user_text, "Hello")
        self.assertEqual(interactions[0].assistant_text, "Hi")
        self.assertEqual(interactions[0].metadata["turn_num"], 1)
        
        self.assertEqual(interactions[1].interaction_id, "s1:role-v2:msg-0004")
        self.assertEqual(interactions[1].user_text, "")
        self.assertEqual(interactions[1].assistant_text, "Hello?")
        self.assertEqual(interactions[1].metadata["source_message_indices"], (3,))
        self.assertEqual(interactions[2].interaction_id, "s1:role-v2:msg-0005")
        self.assertEqual(interactions[2].user_text, "End")
        self.assertEqual(interactions[2].assistant_text, "")
        self.assertEqual(interactions[2].metadata["turn_num"], 3)

    def test_role_aware_pairing_preserves_reversed_and_same_role_messages(self):
        messages = [
            {"role": "assistant", "content": "Orphan answer"},
            {"role": "user", "content": "Question one"},
            {"role": "user", "content": "Question two"},
            {"role": "assistant", "content": "Answer two"},
            {"role": "assistant", "content": "Follow-up answer"},
            {"role": "assistant", "content": "\u200b"},
            {"role": "user", "content": "Last question"},
        ]
        fixture = [{
            "question_id": "roles",
            "haystack_session_ids": ["s"],
            "haystack_dates": ["2026/07/21 (Tue) 14:00"],
            "haystack_sessions": [messages],
        }]
        path = self.temp_dir / "roles.json"
        path.write_text(json.dumps(fixture), encoding="utf-8")

        interactions = LongMemEvalAdapter().load_cases(path)[0].interactions
        self.assertEqual(
            [(i.user_text, i.assistant_text) for i in interactions],
            [
                ("", "Orphan answer"),
                ("Question one", ""),
                ("Question two", "Answer two"),
                ("", "Follow-up answer"),
                ("Last question", ""),
            ],
        )
        self.assertEqual(
            [i.metadata["source_message_indices"] for i in interactions],
            [(0,), (1,), (2, 3), (4,), (6,)],
        )
        self.assertEqual(len({i.interaction_id for i in interactions}), len(interactions))

    def test_has_answer_metadata_follows_messages_into_paired_interactions(self):
        messages = [
            {"role": "assistant", "content": "Earlier answer", "has_answer": True},
            {"role": "user", "content": "Question", "has_answer": False},
            {"role": "assistant", "content": "Answer", "has_answer": True},
            {"role": "user", "content": "Trailing evidence", "has_answer": True},
        ]
        fixture = [{
            "question_id": "answer-flags",
            "haystack_session_ids": ["s"],
            "haystack_dates": ["2026/07/21 (Tue) 14:00"],
            "haystack_sessions": [messages],
        }]
        path = self.temp_dir / "answer-flags.json"
        path.write_text(json.dumps(fixture), encoding="utf-8")

        interactions = LongMemEvalAdapter().load_cases(path)[0].interactions

        self.assertEqual(
            [interaction.metadata["has_answer"] for interaction in interactions],
            [True, True, True],
        )
        self.assertEqual(
            [interaction.metadata["answer_message_indices"] for interaction in interactions],
            [(0,), (2,), (3,)],
        )

    def test_invalid_role_is_not_guessed_from_position(self):
        fixture = [{
            "question_id": "bad-role",
            "haystack_session_ids": ["s"],
            "haystack_dates": ["2026/07/21 (Tue) 14:00"],
            "haystack_sessions": [[{"role": "system", "content": "Do not relabel me"}]],
        }]
        path = self.temp_dir / "bad-role.json"
        path.write_text(json.dumps(fixture), encoding="utf-8")
        with self.assertRaisesRegex(BenchmarkDataError, "Invalid role"):
            LongMemEvalAdapter().load_cases(path)

    def test_old_corpus_cannot_be_silently_mapped_with_new_adapter(self):
        case = LongMemEvalAdapter().load_cases(self.fixture_path)[0]
        with self.assertRaisesRegex(ValueError, "adapter/corpus identity mismatch"):
            build_note_source_index(case, note_identity_version="reserved_slots_v1")
        index = build_note_source_index(
            case, note_identity_version="role_aware_messages_v2"
        )
        self.assertEqual(len(index.entries), len(case.interactions))

    def test_repeated_session_ids_receive_distinct_durable_interaction_ids(self):
        adapter = LongMemEvalAdapter()
        repeated_session_data = [{
            "question_id": "case-repeated-session",
            "haystack_session_ids": ["same-session", "same-session"],
            "haystack_dates": [
                "2026/07/21 (Tue) 14:00",
                "2026/07/22 (Wed) 14:00",
            ],
            "haystack_sessions": [
                [
                    {"role": "user", "content": "First occurrence"},
                    {"role": "assistant", "content": "First response"},
                ],
                [
                    {"role": "user", "content": "Second occurrence"},
                    {"role": "assistant", "content": "Second response"},
                ],
            ],
        }]
        test_file = self.temp_dir / "repeated-session.json"
        test_file.write_text(json.dumps(repeated_session_data), encoding="utf-8")

        interactions = adapter.load_cases(test_file)[0].interactions

        self.assertEqual(interactions[0].interaction_id, "same-session:role-v2:msg-0001")
        self.assertEqual(
            interactions[1].interaction_id,
            "same-session:occ-002:role-v2:msg-0001",
        )
        self.assertEqual(interactions[0].metadata["session_occurrence"], 1)
        self.assertEqual(interactions[1].metadata["session_occurrence"], 2)
        self.assertEqual(
            {interaction.source_id for interaction in interactions},
            {"same-session"},
        )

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
        self.assertEqual(
            query.relevance.evidence_ids,
            (
                "session-a:role-v2:msg-0005",
                "session-b:role-v2:msg-0001",
            ),
        )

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
        
        # Exact answer-bearing interaction.
        note_match = RetrievedNote(
            filename="a.md",
            path=Path("a.md"),
            rank=1,
            score=0.9,
            text="",
            source_id="session-a",
            metadata={"interaction_id": "session-a:role-v2:msg-0005"},
        )
        self.assertTrue(adapter.is_relevant(query, note_match))
        
        # A different note from a gold session is not relevant.
        note_miss = RetrievedNote(
            filename="c.md",
            path=Path("c.md"),
            rank=2,
            score=0.8,
            text="",
            source_id="session-a",
            metadata={"interaction_id": "session-a:role-v2:msg-0001"},
        )
        self.assertFalse(adapter.is_relevant(query, note_miss))
        
        # Unresolved note source (None)
        note_unresolved = RetrievedNote(filename="x.md", path=Path("x.md"), rank=3, score=0.5, text="", source_id=None)
        self.assertFalse(adapter.is_relevant(query, note_unresolved))
        
        # Gold relevance count (unique answer-bearing note interactions)
        self.assertEqual(adapter.gold_relevance_count(query), 2)

    def test_result_metadata(self):
        adapter = LongMemEvalAdapter()
        query = adapter.load_queries(self.fixture_path)[0]
        
        meta = adapter.result_metadata(query)
        self.assertEqual(meta.get("question_category"), "multi-session")
        self.assertEqual(meta.get("gold_session_ids"), ("session-a", "session-b"))
        self.assertEqual(
            meta.get("exact_evidence_interaction_ids"),
            query.relevance.evidence_ids,
        )
        
        query_multi = adapter.load_queries(self.fixture_path)[1]
        meta_multi = adapter.result_metadata(query_multi)
        self.assertEqual(meta_multi.get("question_category"), "single-session")

    def test_output_naming(self):
        adapter = LongMemEvalAdapter()
        case = adapter.load_cases(self.fixture_path)[0]
        self.assertEqual(adapter.output_case_name(case), "case-lme-001")

    def test_microsecond_offset_and_raw_metadata(self):
        adapter = LongMemEvalAdapter()
        cases = adapter.load_cases(self.fixture_path)
        case = cases[0]

        # Session 1: 2026/07/21 (Tue) 10:00 (due to sorting, 10:00 comes before 14:00)
        # Turn 1
        i0 = case.interactions[0]
        self.assertEqual(i0.note_date, date(2026, 7, 21))
        self.assertEqual(i0.note_ordinal, 1)
        self.assertEqual(i0.occurred_at, datetime(2026, 7, 21, 10, 0, 0, 1))
        self.assertEqual(i0.metadata["session_date_time_raw"], "2026/07/21 (Tue) 10:00")

        # Turn 2 was empty and skipped in the fixture, so second interaction gets contiguous ordinal 2
        i1 = case.interactions[1]
        self.assertEqual(i1.note_ordinal, 2)
        self.assertEqual(i1.occurred_at, datetime(2026, 7, 21, 10, 0, 0, 2))

    def test_invalid_question_id_validation(self):
        adapter = LongMemEvalAdapter()

        # Non-string question_id in load_cases
        bad_file = self.temp_dir / "bad_qid.json"
        bad_file.write_text(json.dumps([{"question_id": 12345, "haystack_sessions": []}]), encoding="utf-8")
        with self.assertRaises(BenchmarkDataError) as ctx:
            adapter.load_cases(bad_file)
        self.assertIn("question_id", str(ctx.exception))

        # Missing question_id in load_queries
        with self.assertRaises(BenchmarkDataError) as ctx:
            adapter.load_queries(bad_file)
        self.assertIn("question_id", str(ctx.exception))
