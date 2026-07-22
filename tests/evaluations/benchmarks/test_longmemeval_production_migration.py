import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.evaluations.benchmarks.longmemeval import LongMemEvalAdapter, canonical_case_from_legacy_test_case
from src.evaluations.longmemeval_to_taggraph import (
    process_one_case_with_retries,
    process_one_case,
    _process_one_case_impl,
    get_cache_path,
    generate_with_retry_and_cache,
    extract_user_concepts,
    extract_assistant_concepts,
    map_concepts_to_proposed_tags,
    prune_and_canonicalize_tags,
    map_notes_to_sessions,
)

class TestLongMemEvalProductionMigration(unittest.TestCase):
    def test_legacy_helper_exports(self):
        # 27. Verify legacy exports remain available and callable
        self.assertIsNotNone(get_cache_path)
        self.assertIsNotNone(generate_with_retry_and_cache)
        self.assertIsNotNone(extract_user_concepts)
        self.assertIsNotNone(extract_assistant_concepts)
        self.assertIsNotNone(map_concepts_to_proposed_tags)
        self.assertIsNotNone(prune_and_canonicalize_tags)
        self.assertIsNotNone(map_notes_to_sessions)

    @patch("src.evaluations.longmemeval_to_taggraph.process_one_case")
    @patch("src.evaluations.benchmarking.case_retry.run_case_with_retry")
    def test_retry_utility_use(self, mock_run_retry, mock_process_one_case):
        # Mock inputs
        case_mock = MagicMock()
        case_mock.question_id = "test-q1"
        case_mock.case_id = "test-q1"
        
        process_one_case_with_retries(
            case_mock, Path("."), MagicMock(), "mock",
            no_cache=True, refresh_cache=False, verbose=False,
            case_idx=1, total_cases=1, worker_id=None
        )
        
        # Verify run_case_with_retry was called
        mock_run_retry.assert_called_once()
        args, kwargs = mock_run_retry.call_args
        self.assertEqual(kwargs["case_id"], "test-q1")
        self.assertEqual(kwargs["config"].max_attempts, 3)
        self.assertEqual(kwargs["config"].initial_wait_seconds, 60.0)

    @patch("src.evaluations.benchmarking.ingestion_runner.BenchmarkIngestionRunner.ingest_case")
    def test_shared_runner_use(self, mock_ingest_case):
        # Mock ingestion runner returning dummy result
        from src.evaluations.benchmarking.contracts import IngestionCaseResult
        mock_ingest_case.return_value = IngestionCaseResult(
            benchmark="longmemeval", case_id="test-q1", output_dir=Path("."),
            interactions=(), processed_count=1, skipped_count=0, failed_count=0,
            metrics={"pass3_proposed": 1}
        )
        
        case_mock = MagicMock()
        case_mock.question_id = "test-q1"
        case_mock.question_type = "single-session"
        case_mock.sessions = []
        
        log_file = MagicMock()
        
        # Run process one case
        _process_one_case_impl(
            case_mock, Path("."), MagicMock(), "mock",
            no_cache=True, refresh_cache=False, verbose=False,
            case_idx=1, total_cases=1, worker_id=None, log_file=log_file
        )
        
        # Verify ingest_case was called on the generic runner
        mock_ingest_case.assert_called_once()

    def test_progress_reporter_translation(self):
        from src.evaluations.longmemeval_runtime import LongMemEvalProgressReporter
        from src.evaluations.benchmarking.contracts import BenchmarkCase, BenchmarkInteraction
        
        # Set up mock dashboard structures
        worker_statuses = ["Idle"]
        dashboard_lock = MagicMock()
        draw_dashboard_mock = MagicMock()
        log_fn_mock = MagicMock()
        
        reporter = LongMemEvalProgressReporter(
            case_idx=1,
            total_cases=1,
            worker_id=0,
            dashboard_lock=dashboard_lock,
            worker_statuses=worker_statuses,
            draw_dashboard=draw_dashboard_mock,
            log_fn=log_fn_mock,
            total_sessions=1
        )
        
        # Simulate events
        case = BenchmarkCase("longmemeval", "case-1", "case-1", ())
        reporter.case_started(case)
        log_fn_mock.assert_called_with("[1/1] Starting case-1...")
        self.assertEqual(worker_statuses[0], "[1/1] case-1 - Starting...")
        
        # Interaction started
        from datetime import datetime, date
        interaction = BenchmarkInteraction(
            interaction_id="i-1",
            source_id="s-1",
            session_id="s-1",
            user_text="u",
            assistant_text="a",
            occurred_at=datetime.now(),
            note_date=date.today(),
            note_ordinal=1
        )
        reporter.interaction_started(case, interaction, index=0, total=1)
        self.assertEqual(worker_statuses[0], "[1/1] case-1 - S1/1: checking/skipping existing notes")
        
        # Stage status
        reporter.stage_status("i-1", "user_concepts", "running")
        self.assertEqual(worker_statuses[0], "[1/1] case-1 - S1/1 T1: User=running Assist=pending Map=pending Prune=pending")

    def test_no_duplicate_production_logic(self):
        # 37. Perform AST verification that longmemeval_to_taggraph.py has no local turn loops/remember logic
        import ast
        
        target = Path(__file__).resolve().parent.parent.parent.parent / "src/evaluations/longmemeval_to_taggraph.py"
        self.assertTrue(target.exists())
        
        with open(target, "r", encoding="utf-8") as f:
            code = f.read()
            tree = ast.parse(code)
            
        # Verify no direct call to tg.remember inside process_one_case or _process_one_case_impl
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name in ("process_one_case", "_process_one_case_impl"):
                # Should not call .remember()
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                        self.assertNotEqual(sub.func.attr, "remember")
                        self.assertNotEqual(sub.func.attr, "process_turn")
