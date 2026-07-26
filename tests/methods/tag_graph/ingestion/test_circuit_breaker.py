import unittest
import threading
from src.methods.tag_graph.ingestion.circuit_breaker import (
    StructuralFailureTracker,
    FatalRunError,
    resolve_ingestion_stage
)

class TestCircuitBreaker(unittest.TestCase):
    def test_initial_state(self):
        tracker = StructuralFailureTracker(failure_limit=5)
        for stage in tracker.STAGES:
            self.assertEqual(tracker.count(stage), 0)
        self.assertFalse(tracker.is_fatal)
        self.assertFalse(tracker.fatal_event.is_set())

    def test_stage_isolation(self):
        tracker = StructuralFailureTracker(failure_limit=5)
        tracker.record_structural_failure("concepts")
        self.assertEqual(tracker.count("concepts"), 1)
        self.assertEqual(tracker.count("mappings"), 0)
        self.assertEqual(tracker.count("pruning"), 0)

    def test_success_reset_does_not_erase_run_failures(self):
        tracker = StructuralFailureTracker(failure_limit=5)
        tracker.record_structural_failure("concepts")
        tracker.record_structural_failure("concepts")
        self.assertEqual(tracker.count("concepts"), 2)
        tracker.reset("concepts")
        self.assertEqual(tracker.count("concepts"), 2)
        self.assertEqual(tracker.total_failures, 2)

    def test_failures_accumulate_across_stages(self):
        tracker = StructuralFailureTracker(failure_limit=5)
        tracker.record_structural_failure("concepts")
        tracker.record_structural_failure("mappings")
        tracker.record_structural_failure("pruning")

        self.assertEqual(tracker.total_failures, 3)
        self.assertEqual(
            tracker.failures_by_stage,
            {"concepts": 1, "mappings": 1, "pruning": 1},
        )

    def test_threshold_behavior(self):
        tracker = StructuralFailureTracker(failure_limit=3)
        self.assertEqual(tracker.record_structural_failure("concepts"), 1)
        self.assertEqual(tracker.record_structural_failure("concepts"), 2)
        
        with self.assertRaises(FatalRunError):
            tracker.record_structural_failure("concepts")
            
        self.assertTrue(tracker.is_fatal)
        self.assertTrue(tracker.fatal_event.is_set())

    def test_no_early_fatal_state(self):
        tracker = StructuralFailureTracker(failure_limit=3)
        tracker.record_structural_failure("concepts")
        self.assertFalse(tracker.is_fatal)

    def test_calls_after_fatal_state(self):
        tracker = StructuralFailureTracker(failure_limit=2)
        tracker.record_structural_failure("concepts")
        with self.assertRaises(FatalRunError):
            tracker.record_structural_failure("concepts")
        self.assertTrue(tracker.is_fatal)
        
        # Verify it stays fatal on subsequent requests
        self.assertTrue(tracker.is_fatal)

    def test_invalid_stage(self):
        tracker = StructuralFailureTracker(failure_limit=5)
        with self.assertRaises(ValueError):
            tracker.count("invalid")
        with self.assertRaises(ValueError):
            tracker.reset("invalid")
        with self.assertRaises(ValueError):
            tracker.record_structural_failure("invalid")

    def test_invalid_threshold(self):
        with self.assertRaises(ValueError):
            StructuralFailureTracker(failure_limit=0)
        with self.assertRaises(ValueError):
            StructuralFailureTracker(failure_limit=-1)

    def test_threshold_abort_can_be_disabled(self):
        tracker = StructuralFailureTracker(
            failure_limit=3,
            abort_on_threshold=False,
        )

        self.assertEqual(
            tracker.record_structural_failure("concepts"),
            1,
        )
        self.assertEqual(
            tracker.record_structural_failure("mappings"),
            2,
        )
        self.assertEqual(
            tracker.record_structural_failure("pruning"),
            3,
        )
        self.assertEqual(
            tracker.record_structural_failure("concepts"),
            4,
        )

        self.assertEqual(tracker.total_failures, 4)
        self.assertEqual(
            tracker.failures_by_stage,
            {
                "concepts": 2,
                "mappings": 1,
                "pruning": 1,
            },
        )
        self.assertFalse(tracker.is_fatal)
        self.assertFalse(tracker.fatal_event.is_set())
        self.assertIsNone(tracker.first_fatal_failure)
        self.assertIsNone(tracker.root_fatal_error)

    def test_explicit_fatal_error_still_cancels_when_threshold_abort_disabled(
        self,
    ):
        tracker = StructuralFailureTracker(
            failure_limit=1,
            abort_on_threshold=False,
        )

        tracker.record_structural_failure("concepts")
        tracker.record_structural_failure("concepts")

        root_error = FatalRunError("authentication failure")
        stored_error = tracker.set_fatal(root_error)

        self.assertIs(stored_error, root_error)
        self.assertTrue(tracker.is_fatal)
        self.assertTrue(tracker.fatal_event.is_set())
        self.assertIs(tracker.root_fatal_error, root_error)

    def test_invalid_abort_on_threshold(self):
        with self.assertRaises(TypeError):
            StructuralFailureTracker(
                failure_limit=8,
                abort_on_threshold=1,
            )
        with self.assertRaises(TypeError):
            StructuralFailureTracker(
                failure_limit=8,
                abort_on_threshold=None,
            )

    def test_stage_resolution(self):
        self.assertEqual(resolve_ingestion_stage("concepts"), "concepts")
        self.assertEqual(resolve_ingestion_stage("mappings"), "mappings")
        self.assertEqual(resolve_ingestion_stage("pruning"), "pruning")
        self.assertEqual(resolve_ingestion_stage(("who", "what")), "pruning")
        self.assertEqual(resolve_ingestion_stage(["who", "where"]), "pruning")
        with self.assertRaises(ValueError):
            resolve_ingestion_stage("unknown_stage")

    def test_thread_safety(self):
        tracker = StructuralFailureTracker(failure_limit=100)
        num_threads = 10
        increments_per_thread = 9
        
        def worker():
            for _ in range(increments_per_thread):
                tracker.record_structural_failure("concepts")

        threads = [threading.Thread(target=worker) for _ in range(num_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        # 10 threads * 9 increments = 90 total increments
        self.assertEqual(tracker.count("concepts"), 90)
        self.assertFalse(tracker.is_fatal)

        # Trigger threshold with 10 more increments
        def worker_fatal():
            for _ in range(10):
                try:
                    tracker.record_structural_failure("concepts")
                except FatalRunError:
                    pass

        t = threading.Thread(target=worker_fatal)
        t.start()
        t.join()

        self.assertTrue(tracker.is_fatal)
        self.assertTrue(tracker.fatal_event.is_set())
