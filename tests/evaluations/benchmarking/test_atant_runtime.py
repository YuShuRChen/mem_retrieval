import unittest
import unittest.mock as mock
import tempfile
import shutil
import json
from pathlib import Path
from datetime import date

from src.evaluations.atant_runtime import (
    AtantProgressReporter,
    make_atant_pipeline_factory,
    make_atant_store_factory,
    validate_and_write_manifest,
    get_four_pass_hashes,
)
from src.evaluations.benchmarking.contracts import (
    BenchmarkCase,
    BenchmarkInteraction,
    InteractionIngestionResult,
)
from src.methods.tag_graph.ingestion.circuit_breaker import StructuralFailureTracker

class TestAtantRuntime(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    def test_manifest_creation_and_validation(self):
        case_dir = self.temp_dir / "story_001"
        case_dir.mkdir()

        # Touch a note file to simulate existing notes
        (case_dir / "2026-01-05-001-dummy.md").touch()

        prompt_hashes = get_four_pass_hashes()

        # Write manifest
        validate_and_write_manifest(
            case_dir=case_dir,
            case_id="1",
            ingestion_mode="four-pass",
            prompt_hashes=prompt_hashes,
            resume=False,
            model_context_limit=65536,
            model_output_limit=32768,
        )

        manifest_path = case_dir / "ingestion_manifest.json"
        self.assertTrue(manifest_path.exists())

        # Check content
        manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest_data["ingestion_mode"], "four-pass")
        self.assertEqual(manifest_data["case_id"], "1")

        # Resume validation (same mode succeeds)
        validate_and_write_manifest(
            case_dir=case_dir,
            case_id="1",
            ingestion_mode="four-pass",
            prompt_hashes=prompt_hashes,
            resume=True,
            model_context_limit=65536,
            model_output_limit=32768,
        )

        # Touch a note file again to simulate existing notes
        (case_dir / "2026-01-05-001-dummy.md").touch()

        # Mismatched resume mode fails
        with self.assertRaises(ValueError):
            validate_and_write_manifest(
                case_dir=case_dir,
                case_id="1",
                ingestion_mode="legacy",
                prompt_hashes=prompt_hashes,
                resume=True
            )

    def test_pipeline_and_store_factories(self):
        tracker = StructuralFailureTracker(failure_limit=3)
        pipeline_factory = make_atant_pipeline_factory(
            llm=None,
            structural_failure_tracker=tracker,
            no_cache=True,
            model_context_limit=65536,
            model_output_limit=32768,
        )
        store_factory = make_atant_store_factory()

        case_dir = self.temp_dir / "case"
        case_dir.mkdir()

        pipeline = pipeline_factory(case_dir, print)
        store = store_factory(case_dir)

        self.assertIsNotNone(pipeline)
        self.assertIsNotNone(store)

    def test_progress_reporter_stages(self):
        log_lines = []
        def log_fn(msg):
            log_lines.append(msg)

        reporter = AtantProgressReporter(
            case_idx=1,
            total_cases=1,
            worker_id=0,
            log_fn=log_fn,
            output=mock.MagicMock(),
        )

        case = BenchmarkCase(
            benchmark="atant",
            case_id="1",
            display_name="Story 1",
            interactions=(
                BenchmarkInteraction(
                    interaction_id="1:batch-001",
                    source_id="1:batch-001",
                    session_id="1",
                    user_text="hello",
                    assistant_text="",
                    occurred_at=None,
                    note_date=date(2026, 1, 5),
                    note_ordinal=1,
                    metadata={"batch_index": 0, "raw_time": "Monday"}
                ),
            ),
            metadata={"story_name": "Test Story", "stress_category": "Daily"}
        )

        reporter.case_started(case)
        self.assertEqual(len(log_lines), 1)
        self.assertIn("Story 1/1: 1 Test Story (Daily)", log_lines[0])

        reporter.interaction_started(case, case.interactions[0], 0, 1)
        reporter.stage_status("1:batch-001", "user_concepts", "running")
        self.assertEqual(reporter.stage_stats["user_concepts"], "running")
        self.assertEqual(reporter.stage_stats["assistant_concepts"], "skip")

        res = InteractionIngestionResult(
            interaction_id="1:batch-001",
            note_path=None,
            skipped_existing=False,
            memory_worthy=True,
            stage_status={"user_concepts": "complete", "mapping": "complete", "pruning": "complete"},
            metrics={}
        )
        reporter.interaction_completed(res)
