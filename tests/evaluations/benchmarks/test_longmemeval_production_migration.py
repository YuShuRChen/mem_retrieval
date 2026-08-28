import unittest
from datetime import date, datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.evaluations.benchmarks.longmemeval import LongMemEvalAdapter
from src.evaluations.longmemeval_runtime import canonical_case_from_legacy_test_case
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
    @patch("src.evaluations.ingestion.retry.run_case_with_retry")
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
        self.assertEqual(kwargs["config"].initial_wait_seconds, 15.0)
        self.assertEqual(kwargs["config"].max_wait_seconds, 30.0)

    @patch("src.evaluations.ingestion.runner.BenchmarkIngestionRunner.ingest_case")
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
        
        log_fn_mock = MagicMock()
        output_mock = MagicMock()
        now = [100.0]
        
        reporter = LongMemEvalProgressReporter(
            case_idx=1,
            total_cases=1,
            worker_id=0,
            log_fn=log_fn_mock,
            total_sessions=1,
            output=output_mock,
            provider_attempts=4,
            validation_attempts=3,
            clock=lambda: now[0],
        )
        
        # Simulate events
        case = BenchmarkCase("longmemeval", "case-1", "case-1", ())
        reporter.case_started(case)
        output_mock.case_started.assert_called_once_with(case_id="case-1")
        log_fn_mock.assert_called_with("[1/1] Starting case-1...")
        status_fn = output_mock.worker_status.call_args.args[1]
        self.assertEqual(
            status_fn(),
            "[1/1] case-1 · S0/1 T1/1 · Starting...",
        )
        
        # Interaction started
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
        status_fn = output_mock.worker_status.call_args.args[1]
        self.assertEqual(
            status_fn(),
            "[1/1] case-1 · S1/1 T1/1 · preparing",
        )
        
        # Stage status
        reporter.stage_status("i-1", "user_concepts", "running")
        now[0] = 117.0
        reporter.stage_attempt(
            "i-1",
            "user_concepts",
            "provider_attempt",
            2,
            4,
        )
        status_fn = output_mock.worker_status.call_args.args[1]
        self.assertEqual(
            status_fn(),
            "[1/1] case-1 · S1/1 T1/1 · P1/4 User · "
            "A2/4 · V1/3 · 00:17",
        )

    def test_progress_reporter_uses_session_relative_turn_totals(self):
        from src.evaluations.longmemeval_runtime import (
            LongMemEvalProgressReporter,
        )
        from src.evaluations.benchmarking.contracts import (
            BenchmarkCase,
            BenchmarkInteraction,
        )

        interactions = []
        for session_id, turn_count in (
            ("s1", 1),
            ("s2", 1),
            ("s3", 10),
        ):
            for turn_number in range(1, turn_count + 1):
                interactions.append(BenchmarkInteraction(
                    interaction_id=f"{session_id}-{turn_number}",
                    source_id=f"{session_id}-{turn_number}",
                    session_id=session_id,
                    user_text="u",
                    assistant_text="a",
                    occurred_at=datetime.now(),
                    note_date=date.today(),
                    note_ordinal=turn_number,
                ))

        case = BenchmarkCase(
            "longmemeval",
            "ec81a493",
            "ec81a493",
            tuple(interactions),
        )
        output = MagicMock()
        reporter = LongMemEvalProgressReporter(
            case_idx=40,
            total_cases=500,
            worker_id=39,
            log_fn=lambda _message: None,
            total_sessions=3,
            output=output,
            clock=lambda: 200.0,
        )

        reporter.case_started(case)
        target_index = 9  # Session 3, turn 8.
        reporter.interaction_started(
            case,
            case.interactions[target_index],
            target_index,
            len(case.interactions),
        )
        reporter.stage_status(
            case.interactions[target_index].interaction_id,
            "pruning",
            "running",
        )

        status_fn = output.worker_status.call_args.args[1]
        self.assertEqual(
            status_fn(),
            "[40/500] ec81a493 · S3/3 T8/10 · P4/4 Prune · "
            "A1/3 · V1/3 · 00:00",
        )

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
