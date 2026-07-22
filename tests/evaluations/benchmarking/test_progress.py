import unittest
from pathlib import Path
from datetime import date, datetime

from src.evaluations.benchmarking.contracts import (
    BenchmarkCase,
    BenchmarkInteraction,
    InteractionIngestionResult,
    IngestionCaseResult,
)
from src.evaluations.benchmarking.progress import (
    InteractionProgress,
    CaseProgress,
    RecordingProgressReporter,
    NullProgressReporter,
    PENDING,
    RUNNING,
    LIVE,
    CACHE,
    SKIP,
    FAILED,
    COMPLETE,
)

class TestProgress(unittest.TestCase):
    def test_null_reporter(self):
        # Verify null reporter runs without throwing exceptions
        reporter = NullProgressReporter()
        dt = datetime(2026, 7, 21, 10, 0)
        case = BenchmarkCase(benchmark="b", case_id="c", display_name="C", interactions=())
        inter = BenchmarkInteraction("t1", "s", "u", "a", dt, dt.date())
        res_inter = InteractionIngestionResult("t1", Path("."), False, True, {}, {})
        res_case = IngestionCaseResult("b", "c", Path("."), (), 0, 0, 0, {})
        
        reporter.case_started(case)
        reporter.interaction_started(case, inter, 0, 1)
        reporter.stage_status("t1", "mapping", RUNNING)
        reporter.interaction_completed(res_inter)
        reporter.case_completed(res_case)

    def test_recording_reporter_events(self):
        reporter = RecordingProgressReporter()
        dt = datetime(2026, 7, 21, 10, 0)
        case = BenchmarkCase(benchmark="b", case_id="c", display_name="C", interactions=())
        inter = BenchmarkInteraction("t1", "s", "u", "a", dt, dt.date())
        res_inter = InteractionIngestionResult("t1", Path("."), False, True, {}, {})
        res_case = IngestionCaseResult("b", "c", Path("."), (), 0, 0, 0, {})
        
        reporter.case_started(case)
        reporter.interaction_started(case, inter, 0, 1)
        reporter.stage_status("t1", "mapping", RUNNING)
        reporter.interaction_completed(res_inter)
        reporter.case_completed(res_case)
        
        self.assertEqual(len(reporter.events), 5)
        self.assertEqual(reporter.events[0][0], "case_started")
        self.assertEqual(reporter.events[1][0], "interaction_started")
        self.assertEqual(reporter.events[2][0], "stage_status")
        self.assertEqual(reporter.events[3][0], "interaction_completed")
        self.assertEqual(reporter.events[4][0], "case_completed")

    def test_immutable_state_snapshots(self):
        stage_status = {"user": PENDING, "assistant": PENDING, "mapping": RUNNING, "pruning": PENDING}
        progress = InteractionProgress(
            case_id="c1",
            interaction_id="t1",
            index=0,
            total=5,
            stage_status=stage_status
        )
        
        # Verify immutable (frozen) dataclass behaviors
        with self.assertRaises(Exception):
            progress.index = 1
            
        case_p = CaseProgress(
            case_id="c1",
            status=RUNNING,
            attempt=1,
            completed_interactions=0,
            total_interactions=5,
            current_interaction=progress
        )
        
        with self.assertRaises(Exception):
            case_p.status = COMPLETE

    def test_state_isolation(self):
        # Two case progress objects remain fully isolated
        case1 = CaseProgress("c1", RUNNING, 1, 0, 5)
        case2 = CaseProgress("c2", PENDING, 1, 0, 5)
        
        self.assertEqual(case1.case_id, "c1")
        self.assertEqual(case1.status, RUNNING)
        self.assertEqual(case2.case_id, "c2")
        self.assertEqual(case2.status, PENDING)

    def test_dependency_boundaries(self):
        # 29. Dependency-Boundary Tests
        import ast
        
        modules = [
            "progress.py",
            "case_retry.py",
            "metrics_aggregation.py",
            "diagnostics.py",
            "runtime_contracts.py"
        ]
        
        forbidden_prefixes = (
            "src.methods.tag_graph.ingestion.pipeline",
            "src.evaluations.longmemeval_to_taggraph",
            "src.evaluations.longmemeval_loader",
            "src.evaluations.atant_to_taggraph",
            "src.evaluations.offline_eval",
            "src.evaluations.benchmarks",
        )
        
        base_dir = Path(__file__).resolve().parent.parent.parent.parent / "src/evaluations/benchmarking"
        
        for mod_name in modules:
            mod_file = base_dir / mod_name
            self.assertTrue(mod_file.exists())
            
            with open(mod_file, "r", encoding="utf-8") as f:
                tree = ast.parse(f.read())
                
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        for prefix in forbidden_prefixes:
                            self.assertFalse(
                                alias.name.startswith(prefix),
                                f"{mod_name} imports forbidden {alias.name}"
                            )
                elif isinstance(node, ast.ImportFrom):
                    if node.module:
                        for prefix in forbidden_prefixes:
                            self.assertFalse(
                                node.module.startswith(prefix),
                                f"{mod_name} imports forbidden {node.module}"
                            )
