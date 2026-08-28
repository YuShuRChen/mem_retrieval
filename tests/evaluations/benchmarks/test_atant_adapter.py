import unittest
import tempfile
import shutil
from pathlib import Path
from datetime import date, datetime

from src.evaluations.benchmarking.contracts import BenchmarkCase, BenchmarkQuery, RetrievedNote, RelevanceAnnotation
from src.evaluations.benchmarks.atant import AtantAdapter, parse_atant_offset, slug
from src.evaluations.benchmarking.errors import BenchmarkDataError

class TestAtantAdapter(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.adapter = AtantAdapter()
        from src.evaluations.benchmarking.registry import clear_registry
        clear_registry()

    def tearDown(self):
        shutil.rmtree(self.temp_dir)
        from src.evaluations.benchmarking.registry import clear_registry
        clear_registry()

    def test_protocol_and_identity(self):
        # satisfacer BenchmarkAdapter
        self.assertEqual(self.adapter.name, "atant")
        
        # Explicit registration check
        from src.evaluations.benchmarking.registry import register_adapter, get_adapter, clear_registry
        clear_registry()
        register_adapter(self.adapter)
        self.assertEqual(get_adapter("atant"), self.adapter)
        clear_registry()

    def test_jsonl_loading_and_edge_cases(self):
        # Missing file
        with self.assertRaises(FileNotFoundError):
            self.adapter.load_cases(self.temp_dir / "nonexistent.jsonl")

        # Blank lines and malformed JSON
        malformed_file = self.temp_dir / "malformed.jsonl"
        malformed_file.write_text("""
{"story_id": 1, "story_name": "S1"}

{"story_id": 2, "story_name": "S2", {invalid json}
""", encoding="utf-8")
        with self.assertRaises(BenchmarkDataError):
            self.adapter.load_cases(malformed_file)

        # Non-object lines
        non_object_file = self.temp_dir / "non_object.jsonl"
        non_object_file.write_text("""
[1, 2, 3]
""", encoding="utf-8")
        with self.assertRaises(BenchmarkDataError):
            self.adapter.load_cases(non_object_file)

    def test_split_filtering_and_limits(self):
        valid_file = self.temp_dir / "valid.jsonl"
        valid_file.write_text("""
{"story_id": 1, "story_name": "S1", "split": "core", "category": "cat1"}
{"story_id": 2, "story_name": "S2", "split": "stress_round_2", "category": "cat2"}
{"story_id": 3, "story_name": "S3", "split": "stress_round_3", "category": "cat3"}
""", encoding="utf-8")

        # Core split
        core_cases = self.adapter.load_cases(valid_file, split="core")
        self.assertEqual(len(core_cases), 1)
        self.assertEqual(core_cases[0].case_id, "1")

        # Stress split
        stress_cases = self.adapter.load_cases(valid_file, split="stress_round_2")
        self.assertEqual(len(stress_cases), 1)
        self.assertEqual(stress_cases[0].case_id, "2")

        # Unsupported split
        with self.assertRaises(ValueError):
            self.adapter.load_cases(valid_file, split="invalid")

        # Limit positive and negative
        all_cases = self.adapter.load_cases(valid_file, limit=2)
        self.assertEqual(len(all_cases), 2)
        with self.assertRaises(ValueError):
            self.adapter.load_cases(valid_file, limit=-1)
        self.assertEqual(len(self.adapter.load_cases(valid_file, limit=0)), 0)

    def test_story_identity_and_output_naming(self):
        valid_file = self.temp_dir / "valid.jsonl"
        valid_file.write_text("""
{"story_id": 45, "story_name": "My Story Title!", "split": "core", "category": "none"}
""", encoding="utf-8")

        cases = self.adapter.load_cases(valid_file)
        self.assertEqual(len(cases), 1)
        case = cases[0]
        
        self.assertEqual(case.case_id, "45")
        self.assertEqual(case.metadata["story_name"], "My Story Title!")
        self.assertEqual(case.metadata["split"], "core")
        self.assertEqual(case.metadata["stress_category"], "none")

        # Naming slug parity
        name = self.adapter.output_case_name(case)
        self.assertEqual(name, "045_my_story_title")

    def test_batch_normalization_and_relative_times(self):
        valid_file = self.temp_dir / "valid.jsonl"
        valid_file.write_text('{"story_id": 1, "story_name": "S1", "split": "core", "batches": [{"batch": 1, "time": "Monday 9:00 AM", "user_input": "hello"}, {"batch": 2, "time": "unknown time", "user_input": "  "}, {"batch": 3, "time": "Week 2 Tuesday", "user_input": "world"}]}', encoding="utf-8")

        cases = self.adapter.load_cases(valid_file)
        self.assertEqual(len(cases), 1)
        case = cases[0]
        
        # Turn 2 is skipped (empty user input)
        self.assertEqual(len(case.interactions), 2)
        
        # Interaction 1
        i1 = case.interactions[0]
        self.assertEqual(i1.interaction_id, "1:batch-001")
        self.assertEqual(i1.user_text, "hello")
        self.assertEqual(i1.assistant_text, "")
        self.assertEqual(i1.note_ordinal, 1)
        self.assertEqual(i1.note_date, date(2026, 1, 5)) # Monday anchor

        # Interaction 2 (turn 3 in original, skipped turn 2)
        i2 = case.interactions[1]
        self.assertEqual(i2.interaction_id, "1:batch-003")
        self.assertEqual(i2.user_text, "world")
        self.assertEqual(i2.note_ordinal, 1) # day counter reset since date changed to 2026-01-13
        self.assertEqual(i2.note_date, date(2026, 1, 13)) # week 1 (7) + tuesday (1) = 8 days -> 2026-01-13

    def test_relative_time_parsing_offset(self):
        self.assertEqual(parse_atant_offset("Week 2 Monday"), 7)
        self.assertEqual(parse_atant_offset("week 2 Tuesday"), 8)
        self.assertEqual(parse_atant_offset("second week Wednesday"), 9)
        self.assertEqual(parse_atant_offset("2nd week Thursday"), 3)
        self.assertEqual(parse_atant_offset("Monday"), 0)
        self.assertEqual(parse_atant_offset("Day 4"), 3)
        self.assertEqual(parse_atant_offset("next Friday"), 11)
        self.assertIsNone(parse_atant_offset("unknown relative time"))
        self.assertIsNone(parse_atant_offset(""))

    def test_relevance_matching(self):
        query = BenchmarkQuery(
            benchmark="atant",
            query_id="q1",
            case_id="1",
            question="What?",
            gold_answer="ans",
            relevance=RelevanceAnnotation(expected_substrings=("chess", "hobby"))
        )

        note_match = RetrievedNote(
            filename="1.md", path=Path("1.md"), rank=1, score=0.9,
            text="I started playing Chess as a new HoBBy."
        )
        note_miss = RetrievedNote(
            filename="2.md", path=Path("2.md"), rank=2, score=0.8,
            text="I like playing chess."
        )
        note_empty = RetrievedNote(
            filename="3.md", path=Path("3.md"), rank=3, score=0.7,
            text=""
        )

        self.assertTrue(self.adapter.is_relevant(query, note_match))
        self.assertFalse(self.adapter.is_relevant(query, note_miss))
        self.assertFalse(self.adapter.is_relevant(query, note_empty))

        # Gold relevance count policy
        self.assertIsNone(self.adapter.gold_relevance_count(query))

        # Result metadata
        meta = self.adapter.result_metadata(query)
        self.assertEqual(meta["expected_substrings"], ("chess", "hobby"))

    def test_microsecond_offset_and_raw_metadata(self):
        fixture_path = Path(__file__).resolve().parent.parent.parent / "fixtures/benchmarks/atant/minimal.jsonl"
        cases = self.adapter.load_cases(fixture_path)
        case = cases[0]

        # Case 0, batch 1 is at Monday 9:00 AM, offset 0 -> 2026-01-05
        i0 = case.interactions[0]
        self.assertEqual(i0.note_date, date(2026, 1, 5))
        self.assertEqual(i0.note_ordinal, 1)
        self.assertEqual(i0.occurred_at, datetime(2026, 1, 5, 0, 0, 0, 1))
        self.assertEqual(i0.metadata["session_date_time_raw"], "Monday 9:00 AM")
        self.assertEqual(i0.metadata["raw_time"], "Monday 9:00 AM")

    def test_invalid_story_id_and_batches_validation(self):
        # Missing story_id
        bad_story = self.temp_dir / "bad_story.jsonl"
        bad_story.write_text('{"story_name": "No ID"}', encoding="utf-8")
        with self.assertRaises(BenchmarkDataError) as ctx:
            self.adapter.load_cases(bad_story)
        self.assertIn("story_id", str(ctx.exception))

        with self.assertRaises(BenchmarkDataError) as ctx:
            self.adapter.load_queries(bad_story)
        self.assertIn("story_id", str(ctx.exception))

        # Invalid batches type (not a list)
        bad_batches = self.temp_dir / "bad_batches.jsonl"
        bad_batches.write_text('{"story_id": 1, "batches": "not a list"}', encoding="utf-8")
        with self.assertRaises(BenchmarkDataError) as ctx:
            self.adapter.load_cases(bad_batches)
        self.assertIn("batches", str(ctx.exception))

        # Invalid questions type (not a list)
        bad_questions = self.temp_dir / "bad_questions.jsonl"
        bad_questions.write_text('{"story_id": 1, "questions": 12345}', encoding="utf-8")
        with self.assertRaises(BenchmarkDataError) as ctx:
            self.adapter.load_queries(bad_questions)
        self.assertIn("questions", str(ctx.exception))

        # Invalid expected_contains type (not a list)
        bad_expected = self.temp_dir / "bad_expected.jsonl"
        bad_expected.write_text('{"story_id": 1, "questions": [{"question": "q?", "expected_contains": 123}]}', encoding="utf-8")
        with self.assertRaises(BenchmarkDataError) as ctx:
            self.adapter.load_queries(bad_expected)
        self.assertIn("expected_contains", str(ctx.exception))

    def test_dependency_boundaries(self):
        # 37. AST verification that atant.py does not import forbidden modules
        import ast
        target = Path(__file__).resolve().parent.parent.parent.parent / "src/evaluations/benchmarks/atant.py"
        self.assertTrue(target.exists())

        with open(target, "r", encoding="utf-8") as f:
            code = f.read()
            tree = ast.parse(code)

        forbidden_prefixes = (
            "src.evaluations.benchmarks.longmemeval",
            "src.evaluations.longmemeval_to_taggraph",
            "src.methods.tag_graph.graph",
            "src.methods.tag_graph.ingestion.pipeline",
            "src.llm",
            "src.evaluations.ingestion.cache",
            "src.evaluations.ingestion.artifacts",
        )

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for prefix in forbidden_prefixes:
                        self.assertFalse(
                            alias.name.startswith(prefix),
                            f"atant.py imports forbidden module: {alias.name}"
                        )
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    for prefix in forbidden_prefixes:
                        self.assertFalse(
                            node.module.startswith(prefix),
                            f"atant.py imports forbidden module: {node.module}"
                        )
