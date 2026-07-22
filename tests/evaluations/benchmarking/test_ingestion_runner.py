import unittest
import tempfile
import shutil
from pathlib import Path
from datetime import date, datetime
from typing import Mapping, Any

from src.evaluations.benchmarking.contracts import (
    BenchmarkCase,
    BenchmarkInteraction,
    InteractionIngestionResult,
    IngestionCaseResult,
)
from src.evaluations.benchmarking.ingestion_runner import (
    BenchmarkIngestionRunner,
    BenchmarkIngestionConfig,
)
from src.evaluations.benchmarking.ingestion_protocols import (
    TurnPipeline,
    TagGraphStore,
)
from src.methods.tag_graph.ingestion.contracts import TurnIngestionResult, StageStatus

class FakePipeline(TurnPipeline):
    def __init__(self):
        self.calls = []
        self.has_memory_worthy = True
        self.metrics = {
            "mapping": {"proposed": 2, "retained": 1, "discarded": 1, "expected_candidates": 2, "lost_candidates": 1},
            "pruning": {"proposed": 1, "retained": 1, "discarded": 0}
        }
        
    def process_turn(
        self,
        *,
        turn,
        current_tags,
        context_log="",
        status_callback=None,
    ) -> TurnIngestionResult:
        self.calls.append({
            "turn": turn,
            "current_tags": current_tags,
            "context_log": context_log
        })
        if status_callback:
            status_callback("mapping", "COMPLETED")
            status_callback("pruning", "COMPLETED")
            
        return TurnIngestionResult(
            user_concepts=[],
            assistant_concepts=[],
            candidates=[],
            mappings=[],
            proposed_mappings=[],
            tags={"what": ["topic/hobby"]},
            stage_status=StageStatus("LIVE", "LIVE", "LIVE", "LIVE"),
            metrics=self.metrics,
            has_memory_worthy_content=self.has_memory_worthy
        )


class FakeStore(TagGraphStore):
    def __init__(self, case_dir: Path):
        self.case_dir = case_dir
        self.tags = ["existing/tag"]
        self.remember_calls = []
        
    def current_tags(self) -> list[str]:
        return self.tags
        
    def remember_turn(
        self,
        *,
        conversation_text: str,
        response_json: str,
        note_date: date,
        note_ordinal: int | None = None,
    ) -> Path | None:
        self.remember_calls.append({
            "conversation_text": conversation_text,
            "response_json": response_json,
            "note_date": note_date
        })
        val = note_ordinal if note_ordinal is not None else len(self.remember_calls)
        prefix = f"{note_date.isoformat()}-{val:03d}-"
        note_file = self.case_dir / f"{prefix}note.md"
        note_file.write_text(conversation_text, encoding="utf-8")
        return note_file


class RecordingReporter:
    def __init__(self):
        self.events = []
        
    def case_started(self, case):
        self.events.append(("case_started", case.case_id))
        
    def interaction_started(self, case, interaction, index, total):
        self.events.append(("interaction_started", interaction.interaction_id))
        
    def stage_status(self, interaction_id, stage, status):
        self.events.append(("stage_status", interaction_id, stage, status))
        
    def interaction_completed(self, result):
        self.events.append(("interaction_completed", result.interaction_id))
        
    def case_completed(self, result):
        self.events.append(("case_completed", result.case_id))


class TestIngestionRunner(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.output_dir = self.temp_dir / "case-out"
        
        self.pipeline = FakePipeline()
        self.store = None
        
        def p_factory(case_dir, log_fn):
            return self.pipeline
            
        def s_factory(case_dir):
            self.store = FakeStore(case_dir)
            return self.store
            
        self.p_factory = p_factory
        self.s_factory = s_factory

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    def test_empty_case(self):
        runner = BenchmarkIngestionRunner(
            pipeline_factory=self.p_factory,
            store_factory=self.s_factory
        )
        case = BenchmarkCase(benchmark="locomo", case_id="c1", display_name="C1", interactions=())
        res = runner.ingest_case(case, output_dir=self.output_dir)
        
        self.assertEqual(res.processed_count, 0)
        self.assertEqual(res.skipped_count, 0)
        self.assertEqual(len(self.pipeline.calls), 0)

    def test_one_successful_interaction(self):
        reporter = RecordingReporter()
        runner = BenchmarkIngestionRunner(
            pipeline_factory=self.p_factory,
            store_factory=self.s_factory,
            progress_reporter=reporter
        )
        
        inter = BenchmarkInteraction(
            interaction_id="turn-001",
            source_id="session-a",
            user_text="User utterance",
            assistant_text="Assistant response",
            occurred_at=datetime(2026, 7, 21, 10, 0),
            note_date=date(2026, 7, 21)
        )
        case = BenchmarkCase(
            benchmark="locomo", case_id="c1", display_name="C1", interactions=(inter,)
        )
        
        res = runner.ingest_case(case, output_dir=self.output_dir)
        
        # Verify store and pipeline calls
        self.assertEqual(res.processed_count, 1)
        self.assertEqual(res.skipped_count, 0)
        self.assertEqual(len(self.pipeline.calls), 1)
        self.assertEqual(self.pipeline.calls[0]["current_tags"], ["existing/tag"])
        self.assertEqual(len(self.store.remember_calls), 1)
        
        # Verify written note exists on disk
        self.assertIsNotNone(res.interactions[0].note_path)
        self.assertTrue(res.interactions[0].note_path.exists())
        
        # Verify aggregated metrics
        self.assertEqual(res.metrics.get("pass3_proposed"), 2)
        self.assertEqual(res.metrics.get("pass4_retained"), 1)
        
        # Verify progress reporter calls order
        self.assertEqual(reporter.events[0], ("case_started", "c1"))
        self.assertEqual(reporter.events[1], ("interaction_started", "turn-001"))
        self.assertIn(("stage_status", "turn-001", "mapping", "COMPLETED"), reporter.events)
        self.assertIn(("interaction_completed", "turn-001"), reporter.events)
        self.assertEqual(reporter.events[-1], ("case_completed", "c1"))

    def test_same_date_and_different_date_numbering(self):
        runner = BenchmarkIngestionRunner(
            pipeline_factory=self.p_factory,
            store_factory=self.s_factory
        )
        
        dt1 = datetime(2026, 7, 21, 10, 0)
        dt2 = datetime(2026, 7, 22, 10, 0)
        
        inter1 = BenchmarkInteraction(
            interaction_id="t1", source_id="s1", user_text="U1", assistant_text="A1",
            occurred_at=dt1, note_date=dt1.date()
        )
        inter2 = BenchmarkInteraction(
            interaction_id="t2", source_id="s1", user_text="U2", assistant_text="A2",
            occurred_at=dt1, note_date=dt1.date()
        )
        inter3 = BenchmarkInteraction(
            interaction_id="t3", source_id="s2", user_text="U3", assistant_text="A3",
            occurred_at=dt2, note_date=dt2.date()
        )
        
        case = BenchmarkCase(
            benchmark="locomo", case_id="c1", display_name="C1",
            interactions=(inter1, inter2, inter3)
        )
        
        res = runner.ingest_case(case, output_dir=self.output_dir)
        self.assertEqual(res.processed_count, 3)
        
        # Check written filenames on disk for daily sequential ordinals
        note_paths = [inter_res.note_path for inter_res in res.interactions]
        self.assertTrue(note_paths[0].name.startswith("2026-07-21-001-"))
        self.assertTrue(note_paths[1].name.startswith("2026-07-21-002-"))
        # Reset on date change
        self.assertTrue(note_paths[2].name.startswith("2026-07-22-001-"))

    def test_reserved_ordinal_gap(self):
        runner = BenchmarkIngestionRunner(
            pipeline_factory=self.p_factory,
            store_factory=self.s_factory
        )
        
        dt = datetime(2026, 7, 21, 10, 0)
        
        inter1 = BenchmarkInteraction(
            interaction_id="t1", source_id="s1", user_text="U1", assistant_text="A1",
            occurred_at=dt, note_date=dt.date(), note_ordinal=1
        )
        # GAP: note_ordinal = 3 (simulates empty/skipped turn 2)
        inter2 = BenchmarkInteraction(
            interaction_id="t2", source_id="s1", user_text="U2", assistant_text="A2",
            occurred_at=dt, note_date=dt.date(), note_ordinal=3
        )
        
        case = BenchmarkCase(
            benchmark="locomo", case_id="c1", display_name="C1",
            interactions=(inter1, inter2)
        )
        
        res = runner.ingest_case(case, output_dir=self.output_dir)
        note_paths = [inter_res.note_path for inter_res in res.interactions]
        self.assertTrue(note_paths[0].name.startswith("2026-07-21-001-"))
        self.assertTrue(note_paths[1].name.startswith("2026-07-21-003-"))

    def test_resume_existing_note(self):
        # Create output dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Pre-create note for turn-001
        pre_existing = self.output_dir / "2026-07-21-001-pre.md"
        pre_existing.write_text("pre-existing content", encoding="utf-8")
        
        runner = BenchmarkIngestionRunner(
            pipeline_factory=self.p_factory,
            store_factory=self.s_factory,
            config=BenchmarkIngestionConfig(resume=True)
        )
        
        dt = datetime(2026, 7, 21, 10, 0)
        inter1 = BenchmarkInteraction(
            interaction_id="turn-001", source_id="session-a", user_text="Hello", assistant_text="Hi",
            occurred_at=dt, note_date=dt.date()
        )
        inter2 = BenchmarkInteraction(
            interaction_id="turn-002", source_id="session-a", user_text="Second", assistant_text="Hi",
            occurred_at=dt, note_date=dt.date()
        )
        
        case = BenchmarkCase(
            benchmark="locomo", case_id="c1", display_name="C1",
            interactions=(inter1, inter2)
        )
        
        res = runner.ingest_case(case, output_dir=self.output_dir)
        
        self.assertEqual(res.processed_count, 2)
        self.assertEqual(res.skipped_count, 1) # First turn skipped
        
        # Pipeline called only once (for turn-002)
        self.assertEqual(len(self.pipeline.calls), 1)
        self.assertEqual(self.pipeline.calls[0]["turn"].user_text, "Second")
        # Turn-002 sees history from turn-001 even though turn-001 was resumed/skipped
        self.assertEqual(self.pipeline.calls[0]["turn"].history_context, "User: Hello\nAssistant: Hi")

    def test_candidate_free_turn(self):
        self.pipeline.has_memory_worthy = False
        runner = BenchmarkIngestionRunner(
            pipeline_factory=self.p_factory,
            store_factory=self.s_factory,
            config=BenchmarkIngestionConfig(candidate_free_tag="system/test_no_content")
        )
        
        dt = datetime(2026, 7, 21, 10, 0)
        inter = BenchmarkInteraction(
            interaction_id="turn-001", source_id="s1", user_text="U", assistant_text="A",
            occurred_at=dt, note_date=dt.date()
        )
        case = BenchmarkCase(
            benchmark="locomo", case_id="c1", display_name="C1", interactions=(inter,)
        )
        
        res = runner.ingest_case(case, output_dir=self.output_dir)
        
        # Verify candidate-free tag added
        self.assertEqual(res.metrics.get("turns_zero_surviving_tags"), 1)
        self.assertFalse(res.interactions[0].memory_worthy)
        
        # Verify that response JSON written has the correct tag
        written_json = self.store.remember_calls[0]["response_json"]
        self.assertIn("system/test_no_content", written_json)

    def test_custom_interaction_renderer(self):
        from src.evaluations.benchmarking.interaction_rendering import RenderedInteraction
        
        class CustomRenderer:
            name = "custom"
            def render(self, interaction):
                return RenderedInteraction(
                    prompt_user_text=f"CustomUser: {interaction.user_text}",
                    prompt_assistant_text=f"CustomAssist: {interaction.assistant_text}",
                    history_entry=f"CustomHistory: {interaction.user_text}",
                    conversation_text=f"CustomConv: {interaction.user_text}",
                    metadata={"test": "ok"}
                )

        runner = BenchmarkIngestionRunner(
            pipeline_factory=self.p_factory,
            store_factory=self.s_factory,
            interaction_renderer=CustomRenderer()
        )
        
        dt = datetime(2026, 7, 21, 10, 0)
        inter1 = BenchmarkInteraction(
            interaction_id="turn-001", source_id="s1", user_text="Hello", assistant_text="Hi",
            occurred_at=dt, note_date=dt.date()
        )
        inter2 = BenchmarkInteraction(
            interaction_id="turn-002", source_id="s2", user_text="Hello2", assistant_text="Hi2",
            occurred_at=dt, note_date=dt.date()
        )
        case = BenchmarkCase(
            benchmark="locomo", case_id="c1", display_name="C1", interactions=(inter1, inter2)
        )
        
        res = runner.ingest_case(case, output_dir=self.output_dir)
        self.assertEqual(res.processed_count, 2)
        
        # Verify custom prompt user text passed to pipeline
        self.assertEqual(self.pipeline.calls[0]["turn"].user_text, "CustomUser: Hello")
        self.assertEqual(self.pipeline.calls[0]["turn"].assistant_text, "CustomAssist: Hi")
        
        # Verify custom conversation text saved to storage
        self.assertEqual(self.store.remember_calls[0]["conversation_text"], "CustomConv: Hello")
        
        # Verify rendered history of turn 1 is used in turn 2
        self.assertEqual(self.pipeline.calls[1]["turn"].history_context, "CustomHistory: Hello")

