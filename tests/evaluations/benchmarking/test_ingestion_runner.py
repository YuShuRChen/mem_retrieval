import unittest
import tempfile
import shutil
import threading
from pathlib import Path
from datetime import date, datetime
from typing import Mapping, Any
import pytest

from src.evaluations.benchmarking.contracts import (
    BenchmarkCase,
    BenchmarkInteraction,
    InteractionIngestionResult,
    IngestionCaseResult,
)
from src.evaluations.ingestion.runner import (
    BenchmarkIngestionRunner,
    BenchmarkIngestionConfig,
)
from src.evaluations.ingestion.protocols import (
    TurnPipeline,
    TagGraphStore,
    TagGraphStoreFactory,
    CasePipelineFactory,
    IngestionProgressReporter,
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


def test_cancellation_after_pipeline_prevents_note_write(tmp_path):
    cancel_event = threading.Event()
    pipeline = FakePipeline()
    original_process_turn = pipeline.process_turn

    def process_turn_then_cancel(**kwargs):
        result = original_process_turn(**kwargs)
        cancel_event.set()
        return result

    pipeline.process_turn = process_turn_then_cancel
    store = FakeStore(tmp_path)
    runner = BenchmarkIngestionRunner(
        pipeline_factory=lambda **_kwargs: pipeline,
        store_factory=lambda _case_dir: store,
        cancel_event=cancel_event,
    )
    interaction = BenchmarkInteraction(
        interaction_id="turn-001",
        source_id="session-a",
        user_text="User utterance",
        assistant_text="Assistant response",
        occurred_at=datetime(2026, 7, 21, 10, 0),
        note_date=date(2026, 7, 21),
    )
    case = BenchmarkCase(
        benchmark="locomo",
        case_id="c1",
        display_name="C1",
        interactions=(interaction,),
    )

    with pytest.raises(
        RuntimeError,
        match="cancellation was requested",
    ):
        runner.ingest_case(case, output_dir=tmp_path)

    assert store.remember_calls == []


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
        from src.evaluations.ingestion.rendering import RenderedInteraction
        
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


def make_dummy_turn_result(
    has_memory_worthy_content: bool = True,
    tags: dict = None,
    metrics: dict = None,
) -> TurnIngestionResult:
    return TurnIngestionResult(
        user_concepts=[],
        assistant_concepts=[],
        candidates=[],
        mappings=[],
        proposed_mappings=[],
        tags=tags if tags is not None else {"who": ["Alice"]},
        stage_status=StageStatus("success", "success", "success", "success"),
        metrics=metrics or {},
        has_memory_worthy_content=has_memory_worthy_content,
    )


def make_two_turn_case() -> BenchmarkCase:
    d = date(2026, 1, 1)
    dt = datetime(2026, 1, 1, 12, 0, 0)
    return BenchmarkCase(
        benchmark="test",
        case_id="case-1",
        display_name="Case 1",
        interactions=(
            BenchmarkInteraction(
                interaction_id="int-1",
                source_id="src-1",
                user_text="User msg 1",
                assistant_text="Assistant msg 1",
                occurred_at=dt,
                note_date=d,
            ),
            BenchmarkInteraction(
                interaction_id="int-2",
                source_id="src-2",
                user_text="User msg 2",
                assistant_text="Assistant msg 2",
                occurred_at=dt,
                note_date=d,
            ),
        ),
    )


def test_normal_two_turn_ingestion(tmp_path: Path):
    from unittest.mock import MagicMock
    case = make_two_turn_case()

    mock_pipeline = MagicMock()
    mock_pipeline.process_turn.return_value = make_dummy_turn_result()
    pipeline_factory = MagicMock(return_value=mock_pipeline)

    mock_store = MagicMock()
    mock_store.current_tags.return_value = ["existing/tag"]
    mock_store.remember_turn.side_effect = lambda **kwargs: tmp_path / f"note_{kwargs['note_ordinal']}.md"
    store_factory = MagicMock(return_value=mock_store)

    runner = BenchmarkIngestionRunner(
        pipeline_factory=pipeline_factory,
        store_factory=store_factory,
    )

    result = runner.ingest_case(case, output_dir=tmp_path)

    # Assert pipeline & store created once per case
    pipeline_factory.assert_called_once_with(case_dir=tmp_path, log_fn=runner.log_fn)
    store_factory.assert_called_once_with(tmp_path)

    # current_tags called before each processed turn (2 turns)
    assert mock_store.current_tags.call_count == 2

    # Verify turns passed to pipeline
    calls = mock_pipeline.process_turn.call_args_list
    assert len(calls) == 2

    # Turn 1: history_context == "None"
    turn1 = calls[0].kwargs["turn"]
    assert turn1.user_text == "User msg 1"
    assert turn1.history_context == "None"

    # Turn 2: history_context contains history entry from turn 1
    turn2 = calls[1].kwargs["turn"]
    assert turn2.user_text == "User msg 2"
    assert turn2.history_context != "None"
    assert "User msg 1" in turn2.history_context

    # Remember turn calls
    remember_calls = mock_store.remember_turn.call_args_list
    assert len(remember_calls) == 2
    assert remember_calls[0].kwargs["note_ordinal"] == 1
    assert remember_calls[1].kwargs["note_ordinal"] == 2

    # Result counts
    assert result.processed_count == 2
    assert result.skipped_count == 0
    assert result.failed_count == 0


def test_candidate_free_fallback(tmp_path: Path):
    from unittest.mock import MagicMock
    import json
    case = make_two_turn_case()

    mock_pipeline = MagicMock()
    # Return candidate-free (has_memory_worthy_content=False)
    mock_pipeline.process_turn.return_value = make_dummy_turn_result(
        has_memory_worthy_content=False,
        tags={"who": []},
    )
    pipeline_factory = MagicMock(return_value=mock_pipeline)

    mock_store = MagicMock()
    mock_store.current_tags.return_value = []
    mock_store.remember_turn.return_value = tmp_path / "note_1.md"
    store_factory = MagicMock(return_value=mock_store)

    runner = BenchmarkIngestionRunner(
        pipeline_factory=pipeline_factory,
        store_factory=store_factory,
    )

    result = runner.ingest_case(case, output_dir=tmp_path)

    # Check store.remember_turn passed system/no_memory_worthy_content
    remember_call = mock_store.remember_turn.call_args_list[0]
    response_json_str = remember_call.kwargs["response_json"]
    response_json = json.loads(response_json_str)
    assert response_json["extra"] == ["system/no_memory_worthy_content"]

    # Metrics assert
    assert result.metrics["turns_zero_surviving_tags"] == 2


def test_resume_behavior(tmp_path: Path):
    from unittest.mock import MagicMock
    case = make_two_turn_case()

    # Pre-create note for interaction 1 matching expected prefix 2026-01-01-001-
    existing_note = tmp_path / "2026-01-01-001-int-1.md"
    existing_note.write_text("existing note")

    mock_pipeline = MagicMock()
    mock_pipeline.process_turn.return_value = make_dummy_turn_result()
    pipeline_factory = MagicMock(return_value=mock_pipeline)

    mock_store = MagicMock()
    mock_store.current_tags.return_value = []
    mock_store.remember_turn.return_value = tmp_path / "2026-01-01-002-int-2.md"
    store_factory = MagicMock(return_value=mock_store)

    runner = BenchmarkIngestionRunner(
        pipeline_factory=pipeline_factory,
        store_factory=store_factory,
        config=BenchmarkIngestionConfig(resume=True),
    )

    result = runner.ingest_case(case, output_dir=tmp_path)

    # First interaction skipped, pipeline only called once (for second turn)
    assert mock_pipeline.process_turn.call_count == 1
    assert result.interactions[0].skipped_existing is True
    assert result.skipped_count == 1
    assert result.processed_count == 2

    # Check that turn 2 received history context from skipped turn 1
    turn2 = mock_pipeline.process_turn.call_args.kwargs["turn"]
    assert "User msg 1" in turn2.history_context


def test_metric_aggregation(tmp_path: Path):
    from unittest.mock import MagicMock
    case = make_two_turn_case()

    metrics_turn1 = {
        "mapping": {"proposed": 5, "retained": 3, "discarded": 2, "expected_candidates": 4, "lost_candidates": 1},
        "pruning": {"proposed": 3, "retained": 2, "discarded": 1},
    }
    metrics_turn2 = {
        "mapping": {"proposed": 2, "retained": 2, "discarded": 0, "expected_candidates": 2, "lost_candidates": 0},
        "pruning": {"proposed": 2, "retained": 1, "discarded": 1},
    }

    mock_pipeline = MagicMock()
    mock_pipeline.process_turn.side_effect = [
        make_dummy_turn_result(metrics=metrics_turn1),
        make_dummy_turn_result(metrics=metrics_turn2),
    ]
    pipeline_factory = MagicMock(return_value=mock_pipeline)

    mock_store = MagicMock()
    mock_store.current_tags.return_value = []
    mock_store.remember_turn.return_value = tmp_path / "note.md"
    store_factory = MagicMock(return_value=mock_store)

    runner = BenchmarkIngestionRunner(
        pipeline_factory=pipeline_factory,
        store_factory=store_factory,
    )

    result = runner.ingest_case(case, output_dir=tmp_path)

    assert result.metrics["pass3_proposed"] == 7
    assert result.metrics["pass3_retained"] == 5
    assert result.metrics["pass3_discarded"] == 2
    assert result.metrics["pass3_expected"] == 6
    assert result.metrics["pass3_lost"] == 1
    assert result.metrics["pass4_proposed"] == 5
    assert result.metrics["pass4_retained"] == 3
    assert result.metrics["pass4_discarded"] == 2


def test_empty_rendered_user_text(tmp_path: Path):
    from unittest.mock import MagicMock
    from src.evaluations.ingestion.rendering import RenderedInteraction
    case = make_two_turn_case()

    mock_renderer = MagicMock()
    mock_renderer.render.return_value = RenderedInteraction(
        prompt_user_text="",
        prompt_assistant_text="",
        conversation_text="",
        history_entry="",
    )

    mock_pipeline = MagicMock()
    pipeline_factory = MagicMock(return_value=mock_pipeline)

    mock_store = MagicMock()
    store_factory = MagicMock(return_value=mock_store)

    runner = BenchmarkIngestionRunner(
        pipeline_factory=pipeline_factory,
        store_factory=store_factory,
        interaction_renderer=mock_renderer,
    )

    result = runner.ingest_case(case, output_dir=tmp_path)

    # Pipeline & remember_turn should never be called
    mock_pipeline.process_turn.assert_not_called()
    mock_store.remember_turn.assert_not_called()
    assert result.processed_count == 0


def test_invalid_case_identity(tmp_path: Path):
    from unittest.mock import MagicMock
    runner = BenchmarkIngestionRunner(
        pipeline_factory=MagicMock(),
        store_factory=MagicMock(),
    )

    # Empty benchmark
    case_no_bm = BenchmarkCase(benchmark="", case_id="c1", display_name="c1")
    with pytest.raises(ValueError, match="case.benchmark name must not be empty"):
        runner.ingest_case(case_no_bm, output_dir=tmp_path)

    # Empty case_id
    case_no_id = BenchmarkCase(benchmark="bm", case_id="", display_name="c1")
    with pytest.raises(ValueError, match="case.case_id must not be empty"):
        runner.ingest_case(case_no_id, output_dir=tmp_path)
