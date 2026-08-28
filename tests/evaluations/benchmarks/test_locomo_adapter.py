import ast
import json
import tempfile
import shutil
import unittest
from pathlib import Path
from datetime import date, datetime

from src.evaluations.benchmarking.adapter import BenchmarkAdapter
from src.evaluations.benchmarking.contracts import BenchmarkCase, BenchmarkQuery, RetrievedNote
from src.evaluations.benchmarking.errors import BenchmarkDataError
from src.evaluations.benchmarking.registry import register_adapter, has_adapter, clear_registry
from src.evaluations.benchmarks.locomo import (
    LocomoAdapter,
    _ordered_interaction_datetime,
    normalize_locomo_evidence_ids,
    parse_locomo_date,
    parse_locomo_datetime,
)


class TestLocomoAdapter(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.repo_root = Path(__file__).resolve().parent.parent.parent.parent
        self.fixture_path = self.repo_root / "tests/fixtures/benchmarks/locomo/minimal.json"
        self.adapter = LocomoAdapter()

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    def test_protocol_and_identity(self):
        # Conforms to protocol
        self.assertTrue(isinstance(self.adapter, BenchmarkAdapter))
        self.assertEqual(self.adapter.name, "locomo")

        # Registration works
        clear_registry()
        register_adapter(self.adapter)
        self.assertTrue(has_adapter("locomo"))
        clear_registry()

    def test_dataset_loading_failures(self):
        # Missing file
        with self.assertRaises(FileNotFoundError):
            self.adapter.load_cases(self.temp_dir / "nonexistent.json")

        # Malformed JSON
        bad_json = self.temp_dir / "bad.json"
        bad_json.write_text("{invalid json", encoding="utf-8")
        with self.assertRaises(BenchmarkDataError):
            self.adapter.load_cases(bad_json)

        # Invalid root shape
        bad_root = self.temp_dir / "bad_root.json"
        bad_root.write_text('{"conv-30": {}}', encoding="utf-8")
        with self.assertRaises(BenchmarkDataError):
            self.adapter.load_cases(bad_root)

        # Malformed session date
        bad_date = self.temp_dir / "bad_date.json"
        bad_date.write_text(json.dumps([{
            "sample_id": "conv-bad-date",
            "conversation": {
                "session_1_date_time": "invalid date format",
                "session_1": [{"speaker": "A", "dia_id": "D1:1", "text": "Hi"}],
            },
        }]), encoding="utf-8")
        with self.assertRaises(BenchmarkDataError) as ctx:
            self.adapter.load_cases(bad_date)
        self.assertIn("Malformed or missing date in session 'session_1'", str(ctx.exception))

        # Missing session date
        missing_date = self.temp_dir / "missing_date.json"
        missing_date.write_text(json.dumps([{
            "sample_id": "conv-missing-date",
            "conversation": {
                "session_1": [{"speaker": "A", "dia_id": "D1:1", "text": "Hi"}],
            },
        }]), encoding="utf-8")
        with self.assertRaises(BenchmarkDataError) as ctx:
            self.adapter.load_cases(missing_date)
        self.assertIn("Malformed or missing date in session 'session_1'", str(ctx.exception))

    def test_load_cases_limits_and_splits(self):
        # Limit 0 returns empty
        self.assertEqual(len(self.adapter.load_cases(self.fixture_path, limit=0)), 0)

        # Limit negative raises ValueError
        with self.assertRaises(ValueError):
            self.adapter.load_cases(self.fixture_path, limit=-1)

        # Unsupported split raises ValueError
        with self.assertRaises(ValueError):
            self.adapter.load_cases(self.fixture_path, split="train")

        # Valid load
        cases = self.adapter.load_cases(self.fixture_path, limit=1)
        self.assertEqual(len(cases), 1)
        self.assertEqual(cases[0].case_id, "conv-30")
        self.assertEqual(cases[0].display_name, "conv-30")

    def test_case_boundaries_and_utterances(self):
        cases = self.adapter.load_cases(self.fixture_path)
        self.assertEqual(len(cases), 1)
        case = cases[0]

        # 5 session turns in session_1 + 2 turns in session_2 = 7 interactions
        self.assertEqual(len(case.interactions), 7)
        self.assertEqual(case.metadata["session_count"], 2)

        # Verify raw texts and empty assistant strings
        first_turn = case.interactions[0]
        self.assertEqual(first_turn.user_text, "Hey Jon! Good to see you. What's up? Anything new?")
        self.assertEqual(first_turn.assistant_text, "")
        self.assertEqual(first_turn.metadata["speaker"], "Gina")
        self.assertEqual(first_turn.source_id, "D1:1")
        self.assertEqual(first_turn.session_id, "session_1")

    def test_timestamp_synthesis_and_ordinals(self):
        dt = _ordered_interaction_datetime(
            session_datetime=datetime(2023, 1, 20, 16, 4),
            note_ordinal=3,
        )
        self.assertEqual(dt, datetime(2023, 1, 20, 16, 4, 0, 3))

        cases = self.adapter.load_cases(self.fixture_path)
        case = cases[0]

        # Verify full datetime parsing on first turn (4:04 pm on 20 January, 2023 -> 16:04:00.000001)
        self.assertEqual(case.interactions[0].occurred_at, datetime(2023, 1, 20, 16, 4, 0, 1))
        self.assertEqual(case.interactions[0].note_date, date(2023, 1, 20))
        self.assertEqual(case.interactions[0].note_ordinal, 1)
        self.assertEqual(case.interactions[0].metadata["session_date_time_raw"], "4:04 pm on 20 January, 2023")

        self.assertEqual(case.interactions[1].occurred_at, datetime(2023, 1, 20, 16, 4, 0, 2))
        self.assertEqual(case.interactions[1].note_date, date(2023, 1, 20))
        self.assertEqual(case.interactions[1].note_ordinal, 2)

        # Session 2 turn 1 (2:32 pm on 29 January, 2023 -> 14:32:00.000001)
        self.assertEqual(case.interactions[5].occurred_at, datetime(2023, 1, 29, 14, 32, 0, 1))
        self.assertEqual(case.interactions[5].note_date, date(2023, 1, 29))
        self.assertEqual(case.interactions[5].note_ordinal, 1)
        self.assertEqual(case.interactions[5].metadata["session_date_time_raw"], "2:32 pm on 29 January, 2023")

    def test_duplicate_native_evidence_id_raises_benchmark_data_error(self):
        dup_file = self.temp_dir / "duplicate_dia_id.json"
        dup_file.write_text(json.dumps([{
            "sample_id": "conv-dup",
            "conversation": {
                "session_1_date_time": "4:04 pm on 20 January, 2023",
                "session_1": [
                    {"speaker": "Gina", "dia_id": "D1:1", "text": "Turn 1"},
                    {"speaker": "Jon", "dia_id": "D1:1", "text": "Turn 2 with duplicate ID"},
                ],
            },
        }]), encoding="utf-8")
        with self.assertRaises(BenchmarkDataError) as ctx:
            self.adapter.load_cases(dup_file)
        self.assertIn("Duplicate native evidence ID detected", str(ctx.exception))

    def test_load_queries_sample_id_validation(self):
        # Missing sample_id
        missing_sample_file = self.temp_dir / "missing_sample_id_queries.json"
        missing_sample_file.write_text(json.dumps([{
            "qa": [{"question": "Q?", "answer": "A", "evidence": ["D1:1"]}],
            "conversation": {},
        }]), encoding="utf-8")
        with self.assertRaises(BenchmarkDataError) as ctx:
            self.adapter.load_queries(missing_sample_file)
        self.assertIn("sample_id", str(ctx.exception))

        # Non-string sample_id
        int_sample_file = self.temp_dir / "int_sample_id_queries.json"
        int_sample_file.write_text(json.dumps([{
            "sample_id": 12345,
            "qa": [{"question": "Q?", "answer": "A", "evidence": ["D1:1"]}],
            "conversation": {},
        }]), encoding="utf-8")
        with self.assertRaises(BenchmarkDataError) as ctx:
            self.adapter.load_queries(int_sample_file)
        self.assertIn("non-empty string 'sample_id'", str(ctx.exception))

    def test_multimodal_metadata(self):
        cases = self.adapter.load_cases(self.fixture_path)
        turn = cases[0].interactions[5] # Turn 6 (dia_id D2:1) is the first turn in session 2
        
        self.assertEqual(turn.source_id, "D2:1")
        self.assertTrue(turn.metadata["multimodal"])
        self.assertEqual(turn.metadata["blip_caption"], "a photo of a clothing store with a variety of clothes on display")
        self.assertEqual(turn.metadata["media_type"], "image")
        self.assertEqual(turn.metadata["media_id"], "D2:1")
        # Ensure caption prefix/phrase is NOT in user_text
        self.assertNotIn("a photo of a clothing store", turn.user_text)

    def test_queries_loading_and_categories(self):
        queries = self.adapter.load_queries(self.fixture_path)
        self.assertEqual(len(queries), 2)

        q1, q2 = queries[0], queries[1]

        # Question 1: Single-evidence
        self.assertEqual(q1.query_id, "conv-30_q1")
        self.assertEqual(q1.case_id, "conv-30")
        self.assertEqual(q1.question, "When did Jon lose his job as a banker?")
        self.assertEqual(q1.gold_answer, "19 January, 2023")
        self.assertEqual(q1.question_type, "2")
        self.assertEqual(q1.relevance.evidence_ids, ("D1:2",))
        self.assertEqual(q1.relevance.source_ids, ("D1:2",))
        self.assertEqual(q1.metadata["session_references"], ("session_1",))

        # Question 2: Multi-evidence
        self.assertEqual(q2.query_id, "conv-30_q2")
        self.assertEqual(q2.question, "How do Jon and Gina both like to destress?")
        self.assertEqual(q2.gold_answer, "by dancing")
        self.assertEqual(q2.question_type, "4")
        self.assertEqual(q2.relevance.evidence_ids, ("D1:7", "D1:6"))
        self.assertEqual(q2.relevance.source_ids, ("D1:7", "D1:6"))
        self.assertEqual(q2.metadata["session_references"], ("session_1",))

    def test_evidence_id_normalization_repairs_recoverable_defects(self):
        self.assertEqual(
            normalize_locomo_evidence_ids([
                "D8:6; D9:17",
                "D:11:26",
                "D30:05",
                "D8:6",
                "D",
                "D10:19",
            ]),
            (
                "D8:6",
                "D9:17",
                "D11:26",
                "D30:5",
                "D",
                "D10:19",
            ),
        )

    def test_evidence_id_normalization_accepts_combined_string(self):
        self.assertEqual(
            normalize_locomo_evidence_ids("D9:1 D4:4 D4:6"),
            ("D9:1", "D4:4", "D4:6"),
        )

    def test_query_metadata_preserves_raw_evidence_ids(self):
        queries = self.adapter.load_queries(self.fixture_path)

        self.assertEqual(
            queries[0].metadata["raw_evidence_ids"],
            ("D1:2",),
        )
        self.assertFalse(
            queries[0].metadata["evidence_ids_normalized"]
        )

    def test_query_loading_uses_normalized_ids_for_session_metadata(self):
        dataset = self.temp_dir / "combined_evidence.json"
        dataset.write_text(json.dumps([{
            "sample_id": "conv-test",
            "conversation": {
                "speaker_a": "A",
                "speaker_b": "B",
                "session_1_date_time": (
                    "4:04 pm on 20 January, 2023"
                ),
                "session_1": [{
                    "dia_id": "D8:6",
                    "speaker": "A",
                    "text": "First evidence",
                }],
                "session_2_date_time": (
                    "4:04 pm on 21 January, 2023"
                ),
                "session_2": [{
                    "dia_id": "D9:17",
                    "speaker": "B",
                    "text": "Second evidence",
                    "blip_caption": "a relevant image",
                }],
            },
            "qa": [{
                "question": "What happened?",
                "answer": "Two things",
                "category": 1,
                "evidence": ["D8:6; D9:17"],
            }],
        }]), encoding="utf-8")

        query = self.adapter.load_queries(dataset)[0]

        self.assertEqual(
            query.relevance.evidence_ids,
            ("D8:6", "D9:17"),
        )
        self.assertEqual(
            query.metadata["session_references"],
            ("session_1", "session_2"),
        )
        self.assertTrue(query.metadata["multimodal"])
        self.assertTrue(query.metadata["evidence_ids_normalized"])

    def test_relevance_judgment_and_gold_count(self):
        queries = self.adapter.load_queries(self.fixture_path)
        q1, q2 = queries[0], queries[1]

        # Gold relevance counts
        self.assertEqual(self.adapter.gold_relevance_count(q1), 1)
        self.assertEqual(self.adapter.gold_relevance_count(q2), 2)

        # Relevance matching
        n_match = RetrievedNote(filename="D1-2.md", path=Path("D1-2.md"), rank=1, score=0.9, source_id="D1:2", text="matched note")
        n_mismatch = RetrievedNote(filename="D1-1.md", path=Path("D1-1.md"), rank=1, score=0.9, source_id="D1:1", text="unrelated note")
        n_none = RetrievedNote(filename="none.md", path=Path("none.md"), rank=1, score=0.9, source_id=None, text="no source")

        self.assertTrue(self.adapter.is_relevant(q1, n_match))
        self.assertFalse(self.adapter.is_relevant(q1, n_mismatch))
        self.assertFalse(self.adapter.is_relevant(q1, n_none))

    def test_output_naming(self):
        cases = self.adapter.load_cases(self.fixture_path)
        case = cases[0]

        name = self.adapter.output_case_name(case)
        self.assertEqual(name, "000_conv-30")

        # Punctuation/Unicode sanitization check (instantiate new case since BenchmarkCase is frozen)
        case_alt = BenchmarkCase(
            benchmark="locomo",
            case_id="My Case/ID! \u2605",
            display_name="test",
            metadata={"source_index": 0}
        )
        name_sanitized = self.adapter.output_case_name(case_alt)
        self.assertEqual(name_sanitized, "000_My_Case_ID___")

    def test_dependency_boundaries(self):
        # 33. LoCoMo adapter does not import any concrete ingestion/LLM/benchmark siblings
        target_file = self.repo_root / "src/evaluations/benchmarks/locomo.py"
        with open(target_file, "r", encoding="utf-8") as f:
            tree = ast.parse(f.read())

        forbidden = (
            "src.evaluations.benchmarks.longmemeval",
            "src.evaluations.benchmarks.atant",
            "src.evaluations.longmemeval_to_taggraph",
            "src.evaluations.atant_to_taggraph",
            "src.methods.tag_graph.graph",
            "src.evaluations.ingestion.runner",
            "src.methods.tag_graph.ingestion.pipeline",
            "src.llm",
            "src.evaluations.ingestion.cache",
        )

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn(alias.name, forbidden)
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    self.assertNotIn(node.module, forbidden)
                    for alias in node.names:
                        full_import = f"{node.module}.{alias.name}"
                        self.assertNotIn(full_import, forbidden)
