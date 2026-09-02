import unittest
from tests.ingestion_helpers import normalize_benchmark_case
import tempfile
import shutil
import threading
import json
import copy
from dataclasses import replace
from pathlib import Path
from datetime import date, datetime
from typing import Mapping, Any
import hashlib
from unittest.mock import MagicMock
import pytest

from src.benchmarks.contracts import (
    BenchmarkCase,
    BenchmarkInteraction,
)
from src.ingestion.contracts import (
    InteractionIngestionResult,
    IngestionCaseResult,
)
from src.methods.tag_graph.ingestion.runtime import (
    FourPassCaseRunner,
    FourPassIngestionConfig,
)
from src.methods.tag_graph.ingestion.runtime_protocols import (
    TurnPipeline,
    TagGraphStore,
    TagGraphStoreFactory,
    CasePipelineFactory,
)
from src.ingestion.contracts import IngestionProgressSink as IngestionProgressReporter
from src.methods.tag_graph.ingestion.contracts import (
    FOUR_PASS_PIPELINE_VERSION,
    TurnIngestionResult,
    StageStatus,
)

class FakePipeline(TurnPipeline):
    def __init__(self):
        self.calls = []
        self.has_memory_worthy = True
        self.metrics = {
            "mapping": {
                "proposed": 2,
                "retained": 2,
                "discarded": 0,
                "expected_candidates": 2,
                "lost_candidates": 0,
                "lost_candidate_ids": [],
                "canonical_root_rewrites": 1,
            },
            "pruning": {
                "proposed": 1,
                "retained": 1,
                "discarded": 0,
                "proposed_tags": 1,
                "resolution_groups": 1,
                "deterministic_groups": 0,
                "model_resolved_groups": 1,
                "final_tags": 1,
                "merged": 0,
                "reused_existing": 1,
                "created_new": 0,
                "resolution_decisions": [
                    {
                        "group_key": "8f8c0b6f9c5d36b2e6a779f46c05e11d25b8a5c1044751b2c501f11788f22f94",
                        "candidate_ids": ["u1"],
                        "proposed_tags": ["activity/pottery_calming"],
                        "existing_alternatives": ["activity/pottery_relaxing"],
                        "model_checked": True,
                        "outcome": "reuse_existing",
                        "final_tag": "activity/pottery_relaxing",
                        "reason": "Both describe pottery.",
                    }
                ],
            },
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
        
    def turn_started(self, case, interaction, index, total):
        self.events.append(("turn_started", getattr(interaction, "turn_id", getattr(interaction, "interaction_id", None))))
        
    def stage_status(self, interaction_id, stage, status):
        self.events.append(("stage_status", interaction_id, stage, status))
        
    def turn_completed(self, result):
        self.events.append(("turn_completed", result.interaction_id))
        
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
    runner = FourPassCaseRunner(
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
        runner.ingest_case(normalize_benchmark_case(case), output_dir=tmp_path)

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
        runner = FourPassCaseRunner(
            pipeline_factory=self.p_factory,
            store_factory=self.s_factory
        )
        case = BenchmarkCase(benchmark="locomo", case_id="c1", display_name="C1", interactions=())
        res = runner.ingest_case(normalize_benchmark_case(case), output_dir=self.output_dir)
        
        self.assertEqual(res.processed_count, 0)
        self.assertEqual(res.skipped_count, 0)
        self.assertEqual(len(self.pipeline.calls), 0)

    def test_one_successful_interaction(self):
        reporter = RecordingReporter()
        runner = FourPassCaseRunner(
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
        
        res = runner.ingest_case(normalize_benchmark_case(case), output_dir=self.output_dir)
        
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
        self.assertEqual(reporter.events[1], ("turn_started", "turn-001"))
        self.assertIn(("stage_status", "turn-001", "mapping", "COMPLETED"), reporter.events)
        self.assertIn(("turn_completed", "turn-001"), reporter.events)
        self.assertEqual(reporter.events[-1], ("case_completed", "c1"))

    def test_same_date_and_different_date_numbering(self):
        runner = FourPassCaseRunner(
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
        
        res = runner.ingest_case(normalize_benchmark_case(case), output_dir=self.output_dir)
        self.assertEqual(res.processed_count, 3)
        
        # Check written filenames on disk for daily sequential ordinals
        note_paths = [inter_res.note_path for inter_res in res.interactions]
        self.assertTrue(note_paths[0].name.startswith("2026-07-21-001-"))
        self.assertTrue(note_paths[1].name.startswith("2026-07-21-002-"))
        # Reset on date change
        self.assertTrue(note_paths[2].name.startswith("2026-07-22-001-"))

    def test_reserved_ordinal_gap(self):
        runner = FourPassCaseRunner(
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
        
        res = runner.ingest_case(normalize_benchmark_case(case), output_dir=self.output_dir)
        note_paths = [inter_res.note_path for inter_res in res.interactions]
        self.assertTrue(note_paths[0].name.startswith("2026-07-21-001-"))
        self.assertTrue(note_paths[1].name.startswith("2026-07-21-003-"))

    def test_resume_existing_note(self):
        # Create output dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Pre-create note for turn-001
        pre_existing = self.output_dir / "2026-07-21-001-pre.md"
        pre_existing.write_text("pre-existing content", encoding="utf-8")
        
        import hashlib
        h = hashlib.sha256(b"turn-001").hexdigest()
        audit_dir = self.output_dir / ".ingestion_audit"
        audit_dir.mkdir(parents=True, exist_ok=True)
        audit_data = {
            "schema_version": "canonical_reuse_audit_v1",
            "pipeline_version": FOUR_PASS_PIPELINE_VERSION,
            "benchmark": "locomo",
            "case_id": "c1",
            "interaction_id": "turn-001",
            "note_prefix": "2026-07-21-001-",
            "memory_worthy": True,
            "stage_status": {"user_concepts": "LIVE", "assistant_concepts": "LIVE", "mapping": "LIVE", "pruning": "LIVE"},
            "metrics": self.pipeline.metrics,
        }
        (audit_dir / f"{h}.json").write_text(json.dumps(audit_data), encoding="utf-8")

        runner = FourPassCaseRunner(
            pipeline_factory=self.p_factory,
            store_factory=self.s_factory,
            config=FourPassIngestionConfig(resume=True)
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
        
        res = runner.ingest_case(normalize_benchmark_case(case), output_dir=self.output_dir)
        
        self.assertEqual(res.processed_count, 2)
        self.assertEqual(res.skipped_count, 1) # First turn skipped
        
        # Pipeline called only once (for turn-002)
        self.assertEqual(len(self.pipeline.calls), 1)
        self.assertEqual(self.pipeline.calls[0]["turn"].user_text, "Second")
        # Turn-002 sees history from turn-001 even though turn-001 was resumed/skipped
        self.assertEqual(self.pipeline.calls[0]["turn"].history_context, "User: Hello\nAssistant: Hi")

    def test_candidate_free_turn(self):
        self.pipeline.has_memory_worthy = False
        runner = FourPassCaseRunner(
            pipeline_factory=self.p_factory,
            store_factory=self.s_factory,
            config=FourPassIngestionConfig(candidate_free_tag="system/test_no_content")
        )
        
        dt = datetime(2026, 7, 21, 10, 0)
        inter = BenchmarkInteraction(
            interaction_id="turn-001", source_id="s1", user_text="U", assistant_text="A",
            occurred_at=dt, note_date=dt.date()
        )
        case = BenchmarkCase(
            benchmark="locomo", case_id="c1", display_name="C1", interactions=(inter,)
        )
        
        res = runner.ingest_case(normalize_benchmark_case(case), output_dir=self.output_dir)
        
        # Verify candidate-free tag added
        self.assertEqual(res.metrics.get("turns_zero_surviving_tags"), 1)
        self.assertFalse(res.interactions[0].memory_worthy)
        
        # Verify that response JSON written has the correct tag
        written_json = self.store.remember_calls[0]["response_json"]
        self.assertIn("system/test_no_content", written_json)

    def test_custom_interaction_renderer(self):
        from src.benchmarks.ingestion_rendering import RenderedInteraction
        
        class CustomRenderer:
            name = "custom"
            def render(self, interaction):
                return RenderedInteraction(
                    prompt_user_text=f"CustomUser: {interaction.user_text}",
                    prompt_assistant_text=f"CustomAssist: {interaction.assistant_text}",
                    metadata={"test": "ok"}
                )

        runner = FourPassCaseRunner(
            pipeline_factory=self.p_factory,
            store_factory=self.s_factory,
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
        
        res = runner.ingest_case(
            normalize_benchmark_case(case, renderer=CustomRenderer()),
            output_dir=self.output_dir,
        )
        self.assertEqual(res.processed_count, 2)
        
        # Verify custom prompt user text passed to pipeline
        self.assertEqual(self.pipeline.calls[0]["turn"].user_text, "CustomUser: Hello")
        self.assertEqual(self.pipeline.calls[0]["turn"].assistant_text, "CustomAssist: Hi")
        
        # TagGraph, not the benchmark renderer, owns stored-note Markdown and
        # history formatting: a custom renderer can only influence prompt
        # text/metadata, not the note body or history string directly.
        self.assertEqual(
            self.store.remember_calls[0]["conversation_text"],
            "### User\nCustomUser: Hello\n\n---\n\n### Assistant\nCustomAssist: Hi",
        )

        # Verify rendered history of turn 1 is used in turn 2
        self.assertEqual(
            self.pipeline.calls[1]["turn"].history_context,
            "User: CustomUser: Hello\nAssistant: CustomAssist: Hi",
        )


def make_dummy_turn_result(
    has_memory_worthy_content: bool = True,
    tags: dict = None,
    metrics: dict = None,
) -> TurnIngestionResult:
    if metrics is None:
        metrics = {
            "mapping": {
                "proposed": 2,
                "retained": 2,
                "discarded": 0,
                "expected_candidates": 2,
                "lost_candidates": 0,
                "lost_candidate_ids": [],
                "canonical_root_rewrites": 1,
            },
            "pruning": {
                "proposed": 2,
                "retained": 2,
                "discarded": 0,
                "proposed_tags": 2,
                "resolution_groups": 1,
                "deterministic_groups": 0,
                "model_resolved_groups": 1,
                "final_tags": 1,
                "merged": 1,
                "reused_existing": 1,
                "created_new": 0,
                "resolution_decisions": [
                    {
                        "group_key": "8f8c0b6f9c5d36b2e6a779f46c05e11d25b8a5c1044751b2c501f11788f22f94",
                        "candidate_ids": ["u1", "u2"],
                        "proposed_tags": ["activity/pottery_calming"],
                        "existing_alternatives": ["activity/pottery_relaxing"],
                        "model_checked": True,
                        "outcome": "reuse_existing",
                        "final_tag": "activity/pottery_relaxing",
                        "reason": "Both describe pottery.",
                    }
                ],
            },
        }
    return TurnIngestionResult(
        user_concepts=[],
        assistant_concepts=[],
        candidates=[],
        mappings=[],
        proposed_mappings=[],
        tags=tags if tags is not None else {"who": ["Alice"]},
        stage_status=StageStatus("LIVE", "LIVE", "LIVE", "LIVE"),
        metrics=metrics,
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

    runner = FourPassCaseRunner(
        pipeline_factory=pipeline_factory,
        store_factory=store_factory,
    )

    result = runner.ingest_case(normalize_benchmark_case(case), output_dir=tmp_path)

    # Assert pipeline & store created once per case
    pipeline_factory.assert_called_once_with(case_dir=tmp_path, log_fn=runner.log_fn)
    store_factory.assert_called_once_with(tmp_path)

    # current_tags is read before each turn and once for the final display count.
    assert mock_store.current_tags.call_count == 3
    assert result.metrics["ontology_size"] == 1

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

    runner = FourPassCaseRunner(
        pipeline_factory=pipeline_factory,
        store_factory=store_factory,
    )

    result = runner.ingest_case(normalize_benchmark_case(case), output_dir=tmp_path)

    # Check store.remember_turn passed system/no_memory_worthy_content
    remember_call = mock_store.remember_turn.call_args_list[0]
    response_json_str = remember_call.kwargs["response_json"]
    response_json = json.loads(response_json_str)
    assert response_json["extra"] == ["system/no_memory_worthy_content"]

    # Metrics assert
    assert result.metrics["turns_zero_surviving_tags"] == 2


def test_resume_behavior(tmp_path: Path):
    from unittest.mock import MagicMock
    import hashlib
    case = make_two_turn_case()

    # Pre-create note for interaction 1 matching expected prefix 2026-01-01-001-
    existing_note = tmp_path / "2026-01-01-001-int-1.md"
    existing_note.write_text("existing note")
    audit_dir = tmp_path / ".ingestion_audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256(b"int-1").hexdigest()
    audit_data = {
        "schema_version": "canonical_reuse_audit_v1",
        "pipeline_version": FOUR_PASS_PIPELINE_VERSION,
        "benchmark": "test",
        "case_id": "case-1",
        "interaction_id": "int-1",
        "note_prefix": "2026-01-01-001-",
        "memory_worthy": True,
        "stage_status": {"user_concepts": "LIVE", "assistant_concepts": "LIVE", "mapping": "LIVE", "pruning": "LIVE"},
        "metrics": {
            "mapping": {"proposed": 2, "retained": 2, "discarded": 0, "expected_candidates": 2, "lost_candidates": 0, "lost_candidate_ids": [], "canonical_root_rewrites": 1},
            "pruning": {"proposed": 2, "retained": 2, "discarded": 0, "proposed_tags": 2, "resolution_groups": 1, "deterministic_groups": 0, "model_resolved_groups": 1, "final_tags": 1, "merged": 1, "reused_existing": 1, "created_new": 0, "resolution_decisions": [{"group_key": "8f8c0b6f9c5d36b2e6a779f46c05e11d25b8a5c1044751b2c501f11788f22f94", "candidate_ids": ["u1", "u2"], "proposed_tags": ["activity/pottery_calming"], "existing_alternatives": ["activity/pottery_relaxing"], "model_checked": True, "outcome": "reuse_existing", "final_tag": "activity/pottery_relaxing", "reason": "pottery"}]},
        },
    }
    (audit_dir / f"{h}.json").write_text(json.dumps(audit_data), encoding="utf-8")

    mock_pipeline = MagicMock()
    mock_pipeline.process_turn.return_value = make_dummy_turn_result()
    pipeline_factory = MagicMock(return_value=mock_pipeline)

    mock_store = MagicMock()
    mock_store.current_tags.return_value = []
    mock_store.remember_turn.return_value = tmp_path / "2026-01-01-002-int-2.md"
    store_factory = MagicMock(return_value=mock_store)

    runner = FourPassCaseRunner(
        pipeline_factory=pipeline_factory,
        store_factory=store_factory,
        config=FourPassIngestionConfig(resume=True),
    )

    result = runner.ingest_case(normalize_benchmark_case(case), output_dir=tmp_path)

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
        "mapping": {"proposed": 5, "retained": 3, "discarded": 2, "expected_candidates": 6, "lost_candidates": 1, "lost_candidate_ids": ["u1"]},
        "pruning": {"proposed": 3, "retained": 3, "discarded": 0, "proposed_tags": 3, "resolution_groups": 2, "deterministic_groups": 1, "model_resolved_groups": 1, "final_tags": 2, "merged": 1, "reused_existing": 1, "created_new": 1, "resolution_decisions": [{"group_key": "8f8c0b6f9c5d36b2e6a779f46c05e11d25b8a5c1044751b2c501f11788f22f94", "candidate_ids": ["u1", "u2"], "proposed_tags": ["activity/pottery_calming"], "existing_alternatives": ["activity/pottery_relaxing"], "model_checked": True, "outcome": "reuse_existing", "final_tag": "activity/pottery_relaxing", "reason": "pottery"}, {"group_key": "a1b2c3d4e5f60718293a4b5c6d7e8f90123456789abcdef0123456789abcdef0", "candidate_ids": ["u3"], "proposed_tags": ["activity/origami"], "existing_alternatives": [], "model_checked": False, "outcome": "isolated_new", "final_tag": "activity/origami", "reason": "origami"}]},
    }
    metrics_turn2 = {
        "mapping": {"proposed": 2, "retained": 2, "discarded": 0, "expected_candidates": 2, "lost_candidates": 0, "lost_candidate_ids": []},
        "pruning": {"proposed": 2, "retained": 2, "discarded": 0, "proposed_tags": 2, "resolution_groups": 1, "deterministic_groups": 0, "model_resolved_groups": 1, "final_tags": 1, "merged": 1, "reused_existing": 1, "created_new": 0, "resolution_decisions": [{"group_key": "8f8c0b6f9c5d36b2e6a779f46c05e11d25b8a5c1044751b2c501f11788f22f94", "candidate_ids": ["u1", "u2"], "proposed_tags": ["activity/pottery_calming"], "existing_alternatives": ["activity/pottery_relaxing"], "model_checked": True, "outcome": "reuse_existing", "final_tag": "activity/pottery_relaxing", "reason": "pottery"}]},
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

    runner = FourPassCaseRunner(
        pipeline_factory=pipeline_factory,
        store_factory=store_factory,
    )

    result = runner.ingest_case(normalize_benchmark_case(case), output_dir=tmp_path)

    assert result.metrics["pass3_proposed"] == 7
    assert result.metrics["pass3_retained"] == 5
    assert result.metrics["pass3_discarded"] == 2
    assert result.metrics["pass3_expected"] == 8
    assert result.metrics["pass3_lost"] == 1
    assert result.metrics["pass4_proposed"] == 5
    assert result.metrics["pass4_retained"] == 5
    assert result.metrics["pass4_discarded"] == 0



def test_empty_rendered_user_text(tmp_path: Path):
    from unittest.mock import MagicMock
    from src.benchmarks.ingestion_rendering import RenderedInteraction
    case = make_two_turn_case()

    mock_renderer = MagicMock()
    mock_renderer.render.return_value = RenderedInteraction(
        prompt_user_text="",
        prompt_assistant_text="",
    )

    mock_pipeline = MagicMock()
    pipeline_factory = MagicMock(return_value=mock_pipeline)

    mock_store = MagicMock()
    store_factory = MagicMock(return_value=mock_store)

    runner = FourPassCaseRunner(
        pipeline_factory=pipeline_factory,
        store_factory=store_factory,
    )

    result = runner.ingest_case(
        normalize_benchmark_case(case, renderer=mock_renderer),
        output_dir=tmp_path,
    )

    # Pipeline & remember_turn should never be called
    mock_pipeline.process_turn.assert_not_called()
    mock_store.remember_turn.assert_not_called()
    assert result.processed_count == 0


def test_invalid_case_identity(tmp_path: Path):
    from unittest.mock import MagicMock
    runner = FourPassCaseRunner(
        pipeline_factory=MagicMock(),
        store_factory=MagicMock(),
    )

    # Empty benchmark
    case_no_bm = BenchmarkCase(benchmark="", case_id="c1", display_name="c1")
    with pytest.raises(ValueError, match="case.source must not be empty"):
        runner.ingest_case(
            normalize_benchmark_case(case_no_bm), output_dir=tmp_path
        )

    # Empty case_id
    case_no_id = BenchmarkCase(benchmark="bm", case_id="", display_name="c1")
    with pytest.raises(ValueError, match="case.case_id must not be empty"):
        runner.ingest_case(
            normalize_benchmark_case(case_no_id), output_dir=tmp_path
        )


# ============================================================================
# Phase 6 Behavior Tests
# ============================================================================

try:
    import src.methods.tag_graph.ingestion.decision_audit as decision_audit_mod
    AUDIT_SCHEMA_VERSION = getattr(decision_audit_mod, "AUDIT_SCHEMA_VERSION", None)
    DecisionAuditError = getattr(decision_audit_mod, "DecisionAuditError", None)
    decision_audit_path = getattr(decision_audit_mod, "decision_audit_path", None)
    write_decision_audit_atomic = getattr(decision_audit_mod, "write_decision_audit_atomic", None)
    load_decision_audit = getattr(decision_audit_mod, "load_decision_audit", None)
except ModuleNotFoundError as e:
    if e.name != "src.methods.tag_graph.ingestion.decision_audit":
        raise
    AUDIT_SCHEMA_VERSION = None
    DecisionAuditError = None
    decision_audit_path = None
    write_decision_audit_atomic = None
    load_decision_audit = None


class _RunnerAuditErrorFallback(ValueError):
    pass


def _runner_err_type():
    return DecisionAuditError if DecisionAuditError is not None else _RunnerAuditErrorFallback


def _make_phase6_turn_result(*, empty_pruning: bool = False, stage: str = "LIVE"):
    if empty_pruning:
        pruning_metrics = {}
        pruning_status = "skip"
    else:
        pruning_metrics = {
            "proposed": 2,
            "retained": 2,
            "discarded": 0,
            "proposed_tags": 2,
            "resolution_groups": 1,
            "deterministic_groups": 0,
            "model_resolved_groups": 1,
            "final_tags": 1,
            "merged": 1,
            "reused_existing": 1,
            "created_new": 0,
            "resolution_decisions": [
                {
                    "group_key": "8f8c0b6f9c5d36b2e6a779f46c05e11d25b8a5c1044751b2c501f11788f22f94",
                    "candidate_ids": ["u1", "u2"],
                    "proposed_tags": ["activity/pottery_calming"],
                    "existing_alternatives": ["activity/pottery_relaxing"],
                    "model_checked": True,
                    "outcome": "reuse_existing",
                    "final_tag": "activity/pottery_relaxing",
                    "reason": "Both describe pottery as calming or relaxing.",
                }
            ],
        }
        pruning_status = stage

    return TurnIngestionResult(
        user_concepts=[],
        assistant_concepts=[],
        candidates=[],
        mappings=[],
        proposed_mappings=[],
        tags={"what": ["topic/pottery"]},
        stage_status=StageStatus(stage, stage, stage, pruning_status),
        metrics={
            "mapping": {
                "proposed": 2,
                "retained": 2,
                "discarded": 0,
                "expected_candidates": 2,
                "lost_candidates": 0,
                "lost_candidate_ids": [],
                "canonical_root_rewrites": 1,
            },
            "pruning": pruning_metrics,
        },
        has_memory_worthy_content=True,
    )


def _make_valid_sidecar_fixture() -> dict[str, Any]:
    turn_res = _make_phase6_turn_result()
    return {
        "schema_version": "canonical_reuse_audit_v1",
        "pipeline_version": FOUR_PASS_PIPELINE_VERSION,
        "benchmark": "test_bm",
        "case_id": "case_01",
        "interaction_id": "int-1",
        "note_prefix": "2026-01-01-001-",
        "memory_worthy": True,
        "stage_status": {"user_concepts": "LIVE", "assistant_concepts": "LIVE", "mapping": "LIVE", "pruning": "LIVE"},
        "metrics": {
            "mapping": {
                "proposed": 2,
                "retained": 2,
                "discarded": 0,
                "expected_candidates": 2,
                "lost_candidates": 0,
                "lost_candidate_ids": [],
                "canonical_root_rewrites": 1,
            },
            "pruning": {
                "proposed": 2,
                "retained": 2,
                "discarded": 0,
                "proposed_tags": 2,
                "resolution_groups": 1,
                "deterministic_groups": 0,
                "model_resolved_groups": 1,
                "final_tags": 1,
                "merged": 1,
                "reused_existing": 1,
                "created_new": 0,
                "resolution_decisions": [turn_res.metrics["pruning"]["resolution_decisions"][0]],
            },
        },
    }


def test_phase6_empty_pruning_committed_runner(tmp_path: Path):
    from unittest.mock import MagicMock
    import hashlib

    interaction = BenchmarkInteraction(
        interaction_id="int-empty",
        source_id="src-1",
        user_text="User msg",
        assistant_text="Assistant msg",
        occurred_at=datetime(2026, 1, 1, 12, 0),
        note_date=date(2026, 1, 1),
    )
    case = BenchmarkCase(
        benchmark="test_bm",
        case_id="case_empty",
        display_name="Case Empty",
        interactions=(interaction,),
    )

    mock_pipeline = MagicMock()
    mock_pipeline.process_turn.return_value = _make_phase6_turn_result(empty_pruning=True)

    runner = FourPassCaseRunner(
        pipeline_factory=lambda **kwargs: mock_pipeline,
        store_factory=lambda cdir: FakeStore(cdir),
        config=FourPassIngestionConfig(resume=True),
    )

    # 1. Live run with empty pruning
    res1 = runner.ingest_case(normalize_benchmark_case(case), output_dir=tmp_path)
    assert res1.processed_count == 1
    assert res1.skipped_count == 0
    assert res1.metrics["pass3_canonical_root_rewrites"] == 1
    assert res1.metrics["pass4_proposed_tags"] == 0
    assert res1.metrics["pass4_resolution_groups"] == 0
    assert res1.metrics["pass4_deterministic_groups"] == 0
    assert res1.metrics["pass4_model_resolved_groups"] == 0
    assert res1.metrics["pass4_final_tags"] == 0
    assert res1.metrics["pass4_merged"] == 0
    assert res1.metrics["pass4_reused_existing"] == 0
    assert res1.metrics["pass4_created_new"] == 0

    # Sidecar exists and has empty pruning
    h = hashlib.sha256(b"int-empty").hexdigest()
    audit_path = tmp_path / ".ingestion_audit" / f"{h}.json"
    assert audit_path.is_file()
    audit_data = json.loads(audit_path.read_text(encoding="utf-8"))
    assert audit_data["stage_status"]["pruning"] == "skip"
    assert audit_data["metrics"]["pruning"] == {}

    # 2. Resumed run asserting all nine semantic counters
    res2 = runner.ingest_case(normalize_benchmark_case(case), output_dir=tmp_path)
    assert res2.processed_count == 1
    assert res2.skipped_count == 1
    assert res2.metrics["pass3_canonical_root_rewrites"] == 1
    assert res2.metrics["pass4_proposed_tags"] == 0
    assert res2.metrics["pass4_resolution_groups"] == 0
    assert res2.metrics["pass4_deterministic_groups"] == 0
    assert res2.metrics["pass4_model_resolved_groups"] == 0
    assert res2.metrics["pass4_final_tags"] == 0
    assert res2.metrics["pass4_merged"] == 0
    assert res2.metrics["pass4_reused_existing"] == 0
    assert res2.metrics["pass4_created_new"] == 0


class _SpyReporter:
    def __init__(self):
        self.completed_interactions = []
        self.completed_cases = []

    def case_started(self, case) -> None:
        pass

    def turn_started(self, case, interaction, index, total) -> None:
        pass

    def stage_status(self, interaction_id, stage, status) -> None:
        pass

    def stage_attempt(self, interaction_id, stage, attempt_kind, current, maximum) -> None:
        pass

    def turn_completed(self, result) -> None:
        self.completed_interactions.append(result)

    def case_completed(self, result) -> None:
        self.completed_cases.append(result)


def test_phase6_live_cache_retry_resume_semantic_counts_once(tmp_path: Path):
    from unittest.mock import MagicMock
    import hashlib

    int1 = BenchmarkInteraction(
        interaction_id="int-1",
        source_id="src-1",
        user_text="User msg 1",
        assistant_text="Assistant msg 1",
        occurred_at=datetime(2026, 1, 1, 12, 0),
        note_date=date(2026, 1, 1),
    )
    int2 = BenchmarkInteraction(
        interaction_id="int-2",
        source_id="src-2",
        user_text="User msg 2",
        assistant_text="Assistant msg 2",
        occurred_at=datetime(2026, 1, 2, 12, 0),
        note_date=date(2026, 1, 2),
    )
    case = BenchmarkCase(
        benchmark="test_bm",
        case_id="case_01",
        display_name="Case 01",
        interactions=(int1, int2),
    )

    mock_pipeline = MagicMock()
    # Attempt 1: Pipeline fails on Turn 1
    mock_pipeline.process_turn.side_effect = RuntimeError("Transient pipeline failure on attempt 1")

    reporter = _SpyReporter()
    store = FakeStore(tmp_path)
    runner = FourPassCaseRunner(
        pipeline_factory=lambda **kwargs: mock_pipeline,
        store_factory=lambda cdir: store,
        config=FourPassIngestionConfig(resume=True),
        progress_reporter=reporter,
    )

    # 1. First execution attempt fails
    with pytest.raises(RuntimeError):
        runner.ingest_case(normalize_benchmark_case(case), output_dir=tmp_path)

    # Failed attempt leaves 0 notes, 0 sidecars, 0 completed interactions, 0 completed cases
    assert len(list(tmp_path.glob("*.md"))) == 0
    assert len(list((tmp_path / ".ingestion_audit").glob("*.json"))) == 0 if (tmp_path / ".ingestion_audit").exists() else True
    assert len(reporter.completed_interactions) == 0
    assert len(reporter.completed_cases) == 0

    # 2. Reset pipeline for successful retry: Turn 1 LIVE, Turn 2 cache
    mock_pipeline.process_turn.side_effect = [
        _make_phase6_turn_result(stage="LIVE"),
        _make_phase6_turn_result(stage="cache"),
    ]

    # Retry ingest_case successfully
    res1 = runner.ingest_case(normalize_benchmark_case(case), output_dir=tmp_path)
    assert res1.processed_count == 2
    assert res1.skipped_count == 0
    assert len(reporter.completed_interactions) == 2
    assert len(reporter.completed_cases) == 1
    # Successful retry contributes once across both turns
    assert res1.metrics["pass3_canonical_root_rewrites"] == 2
    assert res1.metrics["pass4_proposed_tags"] == 4
    assert res1.metrics["pass4_resolution_groups"] == 2
    assert res1.metrics["pass4_deterministic_groups"] == 0
    assert res1.metrics["pass4_model_resolved_groups"] == 2
    assert res1.metrics["pass4_final_tags"] == 2
    assert res1.metrics["pass4_merged"] == 2
    assert res1.metrics["pass4_reused_existing"] == 2
    assert res1.metrics["pass4_created_new"] == 0

    # Sidecars verified on disk
    audit_dir = tmp_path / ".ingestion_audit"
    assert audit_dir.is_dir()
    h1 = hashlib.sha256(b"int-1").hexdigest()
    h2 = hashlib.sha256(b"int-2").hexdigest()
    assert (audit_dir / f"{h1}.json").is_file()
    assert (audit_dir / f"{h2}.json").is_file()

    # 3. First resume (all interactions skipped from existing notes + sidecars)
    mock_pipeline.process_turn.reset_mock()
    res2 = runner.ingest_case(normalize_benchmark_case(case), output_dir=tmp_path)
    mock_pipeline.process_turn.assert_not_called()
    assert res2.processed_count == 2
    assert res2.skipped_count == 2
    # Exact nine semantic counters must match res1 exactly
    assert res2.metrics["pass3_canonical_root_rewrites"] == 2
    assert res2.metrics["pass4_proposed_tags"] == 4
    assert res2.metrics["pass4_resolution_groups"] == 2
    assert res2.metrics["pass4_deterministic_groups"] == 0
    assert res2.metrics["pass4_model_resolved_groups"] == 2
    assert res2.metrics["pass4_final_tags"] == 2
    assert res2.metrics["pass4_merged"] == 2
    assert res2.metrics["pass4_reused_existing"] == 2
    assert res2.metrics["pass4_created_new"] == 0

    # 4. Repeated resume asserting all nine counters
    res3 = runner.ingest_case(normalize_benchmark_case(case), output_dir=tmp_path)
    assert res3.processed_count == 2
    assert res3.skipped_count == 2
    assert res3.metrics["pass3_canonical_root_rewrites"] == 2
    assert res3.metrics["pass4_proposed_tags"] == 4
    assert res3.metrics["pass4_resolution_groups"] == 2
    assert res3.metrics["pass4_deterministic_groups"] == 0
    assert res3.metrics["pass4_model_resolved_groups"] == 2
    assert res3.metrics["pass4_final_tags"] == 2
    assert res3.metrics["pass4_merged"] == 2
    assert res3.metrics["pass4_reused_existing"] == 2
    assert res3.metrics["pass4_created_new"] == 0


@pytest.mark.parametrize(
    "case_id",
    [
        "order_audit_before_remember",
        "audit_write_failure_aborts_primary",
        "remember_failure_leaves_orphan",
        "no_note_retry_replaces_valid_orphan",
        "no_note_retry_rejects_malformed_orphan",
        "one_note_requires_sidecar",
        "one_note_mismatched_sidecar_benchmark",
        "one_note_mismatched_sidecar_schema",
        "one_note_mismatched_sidecar_pipeline",
        "one_note_mismatched_sidecar_interaction",
        "one_note_mismatched_sidecar_case",
        "one_note_mismatched_sidecar_prefix",
        "one_note_mismatched_sidecar_malformed_metrics",
        "existing_note_rejects_uncommitted_replace",
        "multiple_notes_integrity_error",
    ],
    ids=[
        "order_audit_before_remember",
        "audit_write_failure_aborts_primary",
        "remember_failure_leaves_orphan",
        "no_note_retry_replaces_valid_orphan",
        "no_note_retry_rejects_malformed_orphan",
        "one_note_requires_sidecar",
        "one_note_mismatched_sidecar_benchmark",
        "one_note_mismatched_sidecar_schema",
        "one_note_mismatched_sidecar_pipeline",
        "one_note_mismatched_sidecar_interaction",
        "one_note_mismatched_sidecar_case",
        "one_note_mismatched_sidecar_prefix",
        "one_note_mismatched_sidecar_malformed_metrics",
        "existing_note_rejects_uncommitted_replace",
        "multiple_notes_integrity_error",
    ],
)
def test_phase6_runner_transaction_and_resume_matrix(tmp_path: Path, monkeypatch, case_id: str):
    from unittest.mock import MagicMock
    import hashlib

    interaction = BenchmarkInteraction(
        interaction_id="int-1",
        source_id="src-1",
        user_text="User msg",
        assistant_text="Assistant msg",
        occurred_at=datetime(2026, 1, 1, 12, 0),
        note_date=date(2026, 1, 1),
    )
    case = BenchmarkCase(
        benchmark="test_bm",
        case_id="case_01",
        display_name="Case 01",
        interactions=(interaction,),
    )

    audit_dir = tmp_path / ".ingestion_audit"
    h1 = hashlib.sha256(b"int-1").hexdigest()
    audit_file = audit_dir / f"{h1}.json"

    call_order_events = []
    reporter = _SpyReporter()

    mock_pipeline = MagicMock()
    mock_pipeline.process_turn.return_value = _make_phase6_turn_result()

    store = FakeStore(tmp_path)
    original_remember = store.remember_turn

    def spy_remember(**kwargs):
        # Assert audit file exists and is written before remember_turn is invoked
        sidecar_exists_before_remember = audit_file.is_file()
        call_order_events.append(("remember_turn", sidecar_exists_before_remember))
        return original_remember(**kwargs)

    store.remember_turn = spy_remember

    runner = FourPassCaseRunner(
        pipeline_factory=lambda **kwargs: mock_pipeline,
        store_factory=lambda cdir: store,
        config=FourPassIngestionConfig(resume=True),
        progress_reporter=reporter,
    )

    if case_id == "order_audit_before_remember":
        res = runner.ingest_case(normalize_benchmark_case(case), output_dir=tmp_path)
        assert res.processed_count == 1
        assert len(call_order_events) == 1
        # Proves sidecar was written to disk prior to remember_turn execution
        assert call_order_events[0] == ("remember_turn", True)
        assert len(reporter.completed_interactions) == 1
        assert len(reporter.completed_cases) == 1

    elif case_id == "audit_write_failure_aborts_primary":
        # Make audit dir blocked by an ordinary file to force audit write failure
        audit_dir.write_text("blocking file", encoding="utf-8")
        with pytest.raises((_runner_err_type(), OSError)):
            runner.ingest_case(normalize_benchmark_case(case), output_dir=tmp_path)
        # Primary mutation never called, zero note creation, zero completed interactions
        assert len(store.remember_calls) == 0
        assert len(list(tmp_path.glob("*.md"))) == 0
        assert len(reporter.completed_interactions) == 0
        assert len(reporter.completed_cases) == 0

    elif case_id == "remember_failure_leaves_orphan":
        store.remember_turn = MagicMock(side_effect=RuntimeError("disk full during remember"))
        with pytest.raises(RuntimeError):
            runner.ingest_case(normalize_benchmark_case(case), output_dir=tmp_path)
        # Sidecar was written before remember_turn failed (orphan)
        assert audit_file.is_file()
        # No note written, zero completed interactions
        assert len(list(tmp_path.glob("*.md"))) == 0
        assert len(reporter.completed_interactions) == 0
        assert len(reporter.completed_cases) == 0

    elif case_id == "no_note_retry_replaces_valid_orphan":
        # Pre-seed valid orphan from a fully valid audit fixture matching candidate coverage
        audit_dir.mkdir(parents=True, exist_ok=True)
        old_orphan = {
            "schema_version": "canonical_reuse_audit_v1",
            "pipeline_version": FOUR_PASS_PIPELINE_VERSION,
            "benchmark": "test_bm",
            "case_id": "case_01",
            "interaction_id": "int-1",
            "note_prefix": "2026-01-01-001-",
            "memory_worthy": True,
            "stage_status": {"user_concepts": "LIVE", "assistant_concepts": "LIVE", "mapping": "LIVE", "pruning": "LIVE"},
            "metrics": {
                "mapping": {"proposed": 2, "retained": 2, "discarded": 0, "expected_candidates": 2, "lost_candidates": 0, "lost_candidate_ids": [], "canonical_root_rewrites": 0},
                "pruning": {
                    "proposed": 2,
                    "retained": 2,
                    "discarded": 0,
                    "proposed_tags": 2,
                    "resolution_groups": 1,
                    "deterministic_groups": 0,
                    "model_resolved_groups": 1,
                    "final_tags": 1,
                    "merged": 1,
                    "reused_existing": 1,
                    "created_new": 0,
                    "resolution_decisions": [
                        {
                            "group_key": "8f8c0b6f9c5d36b2e6a779f46c05e11d25b8a5c1044751b2c501f11788f22f94",
                            "candidate_ids": ["u1", "u2"],
                            "proposed_tags": ["activity/pottery_calming"],
                            "existing_alternatives": ["activity/pottery_relaxing"],
                            "model_checked": True,
                            "outcome": "reuse_existing",
                            "final_tag": "activity/pottery_relaxing",
                            "reason": "Both describe pottery.",
                        }
                    ],
                },
            },
        }
        audit_file.write_text(json.dumps(old_orphan), encoding="utf-8")
        old_bytes = audit_file.read_bytes()

        write_flags = []
        if write_decision_audit_atomic is not None:
            real_write = write_decision_audit_atomic
            def spy_write(*args, **kwargs):
                write_flags.append(kwargs.get("allow_replace_uncommitted", False))
                return real_write(*args, **kwargs)
            monkeypatch.setattr("src.methods.tag_graph.ingestion.runtime.write_decision_audit_atomic", spy_write)

        # Retry with no note present replaces orphan cleanly and finishes turn
        res = runner.ingest_case(normalize_benchmark_case(case), output_dir=tmp_path)
        assert res.processed_count == 1
        assert res.skipped_count == 0
        assert audit_file.is_file()
        # Byte content replaced with exact expected canonical content
        assert audit_file.read_bytes() != old_bytes
        new_audit = json.loads(audit_file.read_text(encoding="utf-8"))
        assert new_audit["metrics"]["mapping"]["canonical_root_rewrites"] == 1
        expected_canonical_bytes = json.dumps(
            new_audit,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8") + b"\n"
        assert audit_file.read_bytes() == expected_canonical_bytes
        assert write_flags == [True]

    elif case_id == "no_note_retry_rejects_malformed_orphan":
        # Pre-seed malformed orphan (empty JSON object)
        audit_dir.mkdir(parents=True, exist_ok=True)
        audit_file.write_text("{}", encoding="utf-8")

        mock_pipeline.process_turn.reset_mock()
        # Retry fails closed because orphan cannot be validated for same-identity replacement
        with pytest.raises(_runner_err_type()):
            runner.ingest_case(normalize_benchmark_case(case), output_dir=tmp_path)
        mock_pipeline.process_turn.assert_not_called()
        assert len(store.remember_calls) == 0
        assert audit_file.read_text(encoding="utf-8") == "{}"
        assert len(reporter.completed_interactions) == 0
        assert len(reporter.completed_cases) == 0

    elif case_id == "one_note_requires_sidecar":
        # Pre-create note without sidecar
        note_file = tmp_path / "2026-01-01-001-note.md"
        note_file.write_text("existing note", encoding="utf-8")

        write_calls = []
        if write_decision_audit_atomic is not None:
            real_write = write_decision_audit_atomic
            def spy_write(*args, **kwargs):
                write_calls.append(kwargs)
                return real_write(*args, **kwargs)
            monkeypatch.setattr("src.methods.tag_graph.ingestion.runtime.write_decision_audit_atomic", spy_write)

        mock_pipeline.process_turn.reset_mock()
        with pytest.raises((_runner_err_type(), RuntimeError)):
            runner.ingest_case(normalize_benchmark_case(case), output_dir=tmp_path)
        mock_pipeline.process_turn.assert_not_called()
        assert len(store.remember_calls) == 0
        assert write_calls == []
        assert len(reporter.completed_interactions) == 0
        assert len(reporter.completed_cases) == 0

    elif case_id == "one_note_mismatched_sidecar_benchmark":
        note_file = tmp_path / "2026-01-01-001-note.md"
        note_file.write_text("existing note", encoding="utf-8")
        audit_dir.mkdir(parents=True, exist_ok=True)
        mismatched_audit = _make_valid_sidecar_fixture()
        mismatched_audit["benchmark"] = "wrong_bm"
        audit_file.write_text(json.dumps(mismatched_audit), encoding="utf-8")
        orig_audit_bytes = audit_file.read_bytes()

        write_calls = []
        if write_decision_audit_atomic is not None:
            real_write = write_decision_audit_atomic
            def spy_write(*args, **kwargs):
                write_calls.append(kwargs)
                return real_write(*args, **kwargs)
            monkeypatch.setattr("src.methods.tag_graph.ingestion.runtime.write_decision_audit_atomic", spy_write)

        mock_pipeline.process_turn.reset_mock()
        with pytest.raises((_runner_err_type(), RuntimeError)):
            runner.ingest_case(normalize_benchmark_case(case), output_dir=tmp_path)
        mock_pipeline.process_turn.assert_not_called()
        assert len(store.remember_calls) == 0
        assert write_calls == []
        assert audit_file.read_bytes() == orig_audit_bytes
        assert len(reporter.completed_interactions) == 0
        assert len(reporter.completed_cases) == 0

    elif case_id == "one_note_mismatched_sidecar_schema":
        note_file = tmp_path / "2026-01-01-001-note.md"
        note_file.write_text("existing note", encoding="utf-8")
        audit_dir.mkdir(parents=True, exist_ok=True)
        mismatched_audit = _make_valid_sidecar_fixture()
        mismatched_audit["schema_version"] = "wrong_schema_v2"
        audit_file.write_text(json.dumps(mismatched_audit), encoding="utf-8")
        orig_audit_bytes = audit_file.read_bytes()

        write_calls = []
        if write_decision_audit_atomic is not None:
            real_write = write_decision_audit_atomic
            def spy_write(*args, **kwargs):
                write_calls.append(kwargs)
                return real_write(*args, **kwargs)
            monkeypatch.setattr("src.methods.tag_graph.ingestion.runtime.write_decision_audit_atomic", spy_write)

        mock_pipeline.process_turn.reset_mock()
        with pytest.raises((_runner_err_type(), RuntimeError)):
            runner.ingest_case(normalize_benchmark_case(case), output_dir=tmp_path)
        mock_pipeline.process_turn.assert_not_called()
        assert len(store.remember_calls) == 0
        assert write_calls == []
        assert audit_file.read_bytes() == orig_audit_bytes
        assert len(reporter.completed_interactions) == 0
        assert len(reporter.completed_cases) == 0

    elif case_id == "one_note_mismatched_sidecar_pipeline":
        note_file = tmp_path / "2026-01-01-001-note.md"
        note_file.write_text("existing note", encoding="utf-8")
        audit_dir.mkdir(parents=True, exist_ok=True)
        mismatched_audit = _make_valid_sidecar_fixture()
        mismatched_audit["pipeline_version"] = "wrong_pipeline_v3"
        audit_file.write_text(json.dumps(mismatched_audit), encoding="utf-8")
        orig_audit_bytes = audit_file.read_bytes()

        write_calls = []
        if write_decision_audit_atomic is not None:
            real_write = write_decision_audit_atomic
            def spy_write(*args, **kwargs):
                write_calls.append(kwargs)
                return real_write(*args, **kwargs)
            monkeypatch.setattr("src.methods.tag_graph.ingestion.runtime.write_decision_audit_atomic", spy_write)

        mock_pipeline.process_turn.reset_mock()
        with pytest.raises((_runner_err_type(), RuntimeError)):
            runner.ingest_case(normalize_benchmark_case(case), output_dir=tmp_path)
        mock_pipeline.process_turn.assert_not_called()
        assert len(store.remember_calls) == 0
        assert write_calls == []
        assert audit_file.read_bytes() == orig_audit_bytes
        assert len(reporter.completed_interactions) == 0
        assert len(reporter.completed_cases) == 0

    elif case_id == "one_note_mismatched_sidecar_interaction":
        # Pre-create note and mismatched sidecar interaction_id
        note_file = tmp_path / "2026-01-01-001-note.md"
        note_file.write_text("existing note", encoding="utf-8")
        audit_dir.mkdir(parents=True, exist_ok=True)
        mismatched_audit = _make_valid_sidecar_fixture()
        mismatched_audit["interaction_id"] = "int-wrong-mismatch"
        audit_file.write_text(json.dumps(mismatched_audit), encoding="utf-8")
        orig_audit_bytes = audit_file.read_bytes()

        write_calls = []
        if write_decision_audit_atomic is not None:
            real_write = write_decision_audit_atomic
            def spy_write(*args, **kwargs):
                write_calls.append(kwargs)
                return real_write(*args, **kwargs)
            monkeypatch.setattr("src.methods.tag_graph.ingestion.runtime.write_decision_audit_atomic", spy_write)

        mock_pipeline.process_turn.reset_mock()
        with pytest.raises((_runner_err_type(), RuntimeError)):
            runner.ingest_case(normalize_benchmark_case(case), output_dir=tmp_path)
        mock_pipeline.process_turn.assert_not_called()
        assert len(store.remember_calls) == 0
        assert write_calls == []
        assert audit_file.read_bytes() == orig_audit_bytes
        assert len(reporter.completed_interactions) == 0
        assert len(reporter.completed_cases) == 0

    elif case_id == "one_note_mismatched_sidecar_case":
        # Pre-create note and mismatched sidecar case_id
        note_file = tmp_path / "2026-01-01-001-note.md"
        note_file.write_text("existing note", encoding="utf-8")
        audit_dir.mkdir(parents=True, exist_ok=True)
        mismatched_audit = _make_valid_sidecar_fixture()
        mismatched_audit["case_id"] = "wrong_case_id"
        audit_file.write_text(json.dumps(mismatched_audit), encoding="utf-8")
        orig_audit_bytes = audit_file.read_bytes()

        write_calls = []
        if write_decision_audit_atomic is not None:
            real_write = write_decision_audit_atomic
            def spy_write(*args, **kwargs):
                write_calls.append(kwargs)
                return real_write(*args, **kwargs)
            monkeypatch.setattr("src.methods.tag_graph.ingestion.runtime.write_decision_audit_atomic", spy_write)

        mock_pipeline.process_turn.reset_mock()
        with pytest.raises((_runner_err_type(), RuntimeError)):
            runner.ingest_case(normalize_benchmark_case(case), output_dir=tmp_path)
        mock_pipeline.process_turn.assert_not_called()
        assert len(store.remember_calls) == 0
        assert write_calls == []
        assert audit_file.read_bytes() == orig_audit_bytes
        assert len(reporter.completed_interactions) == 0
        assert len(reporter.completed_cases) == 0

    elif case_id == "one_note_mismatched_sidecar_prefix":
        # Pre-create note and mismatched sidecar note_prefix
        note_file = tmp_path / "2026-01-01-001-note.md"
        note_file.write_text("existing note", encoding="utf-8")
        audit_dir.mkdir(parents=True, exist_ok=True)
        mismatched_audit = _make_valid_sidecar_fixture()
        mismatched_audit["note_prefix"] = "wrong-prefix-"
        audit_file.write_text(json.dumps(mismatched_audit), encoding="utf-8")
        orig_audit_bytes = audit_file.read_bytes()

        write_calls = []
        if write_decision_audit_atomic is not None:
            real_write = write_decision_audit_atomic
            def spy_write(*args, **kwargs):
                write_calls.append(kwargs)
                return real_write(*args, **kwargs)
            monkeypatch.setattr("src.methods.tag_graph.ingestion.runtime.write_decision_audit_atomic", spy_write)

        mock_pipeline.process_turn.reset_mock()
        with pytest.raises((_runner_err_type(), RuntimeError)):
            runner.ingest_case(normalize_benchmark_case(case), output_dir=tmp_path)
        mock_pipeline.process_turn.assert_not_called()
        assert len(store.remember_calls) == 0
        assert write_calls == []
        assert audit_file.read_bytes() == orig_audit_bytes
        assert len(reporter.completed_interactions) == 0
        assert len(reporter.completed_cases) == 0

    elif case_id == "one_note_mismatched_sidecar_malformed_metrics":
        note_file = tmp_path / "2026-01-01-001-note.md"
        note_file.write_text("existing note", encoding="utf-8")
        audit_dir.mkdir(parents=True, exist_ok=True)
        mismatched_audit = _make_valid_sidecar_fixture()
        # Mutate exactly one field: negative proposed count
        mismatched_audit["metrics"]["mapping"]["proposed"] = -5
        audit_file.write_text(json.dumps(mismatched_audit), encoding="utf-8")
        orig_audit_bytes = audit_file.read_bytes()

        write_calls = []
        if write_decision_audit_atomic is not None:
            real_write = write_decision_audit_atomic
            def spy_write(*args, **kwargs):
                write_calls.append(kwargs)
                return real_write(*args, **kwargs)
            monkeypatch.setattr("src.methods.tag_graph.ingestion.runtime.write_decision_audit_atomic", spy_write)

        mock_pipeline.process_turn.reset_mock()
        with pytest.raises((_runner_err_type(), RuntimeError)):
            runner.ingest_case(normalize_benchmark_case(case), output_dir=tmp_path)
        mock_pipeline.process_turn.assert_not_called()
        assert len(store.remember_calls) == 0
        assert write_calls == []
        assert audit_file.read_bytes() == orig_audit_bytes
        assert len(reporter.completed_interactions) == 0
        assert len(reporter.completed_cases) == 0

    elif case_id == "existing_note_rejects_uncommitted_replace":
        # A committed note exists, but uncommitted replacement is attempted
        note_file = tmp_path / "2026-01-01-001-note.md"
        note_file.write_text("committed note", encoding="utf-8")
        audit_dir.mkdir(parents=True, exist_ok=True)
        existing_audit = _make_valid_sidecar_fixture()
        audit_file.write_text(json.dumps(existing_audit), encoding="utf-8")
        orig_bytes = audit_file.read_bytes()

        write_calls = []
        if write_decision_audit_atomic is not None:
            real_write = write_decision_audit_atomic
            def spy_write(*args, **kwargs):
                write_calls.append(kwargs.get("allow_replace_uncommitted", False))
                return real_write(*args, **kwargs)
            monkeypatch.setattr("src.methods.tag_graph.ingestion.runtime.write_decision_audit_atomic", spy_write)

        # Attempt to run pipeline with different metrics when note already exists must not overwrite audit
        mock_pipeline.process_turn.return_value = _make_phase6_turn_result(empty_pruning=True)
        mock_pipeline.process_turn.reset_mock()
        res = runner.ingest_case(normalize_benchmark_case(case), output_dir=tmp_path)
        mock_pipeline.process_turn.assert_not_called()
        assert len(store.remember_calls) == 0
        assert write_calls == []
        assert res.skipped_count == 1
        assert audit_file.read_bytes() == orig_bytes
        assert res.metrics["pass3_canonical_root_rewrites"] == 1

    elif case_id == "multiple_notes_integrity_error":
        # Pre-create two notes matching same prefix
        (tmp_path / "2026-01-01-001-note1.md").write_text("note1", encoding="utf-8")
        (tmp_path / "2026-01-01-001-note2.md").write_text("note2", encoding="utf-8")

        write_calls = []
        if write_decision_audit_atomic is not None:
            real_write = write_decision_audit_atomic
            def spy_write(*args, **kwargs):
                write_calls.append(kwargs)
                return real_write(*args, **kwargs)
            monkeypatch.setattr("src.methods.tag_graph.ingestion.runtime.write_decision_audit_atomic", spy_write)

        mock_pipeline.process_turn.reset_mock()
        with pytest.raises(RuntimeError):
            runner.ingest_case(normalize_benchmark_case(case), output_dir=tmp_path)
        mock_pipeline.process_turn.assert_not_called()
        assert len(store.remember_calls) == 0
        assert write_calls == []
        assert len(reporter.completed_interactions) == 0
        assert len(reporter.completed_cases) == 0


def test_phase6_runner_projects_audit_excluding_extraction_stage(tmp_path: Path):
    """Prove that real pipeline metrics containing an extraction stage are projected to

    {mapping, pruning} in the audit, extraction diagnostics are excluded from sidecar bytes,
    and semantic metrics aggregate exactly once on live run and resume.
    """
    interaction = BenchmarkInteraction(
        interaction_id="int-extract-1",
        source_id="src-1",
        user_text="User message with extraction",
        assistant_text="Assistant response",
        occurred_at=datetime(2026, 1, 1, 12, 0),
        note_date=date(2026, 1, 1),
    )
    case = BenchmarkCase(
        benchmark="test_extract_bm",
        case_id="case_extract_01",
        display_name="Case Extract 01",
        interactions=(interaction,),
    )

    turn_res = _make_phase6_turn_result()
    # Inject real extraction stage with sensitive diagnostic data
    turn_res.metrics["extraction"] = {
        "user_concepts": 2,
        "assistant_concepts": 1,
        "raw_prompt_secret": "TOP_SECRET_DIAGNOSTIC_PROMPT_DO_NOT_LEAK",
        "source_evidence_raw": "RAW_SOURCE_DOCUMENT_CONTENT",
    }
    metrics_snapshot = copy.deepcopy(turn_res.metrics)

    mock_pipeline = MagicMock()
    mock_pipeline.process_turn.return_value = turn_res
    reporter = _SpyReporter()

    store = FakeStore(tmp_path)
    runner = FourPassCaseRunner(
        pipeline_factory=lambda **kwargs: mock_pipeline,
        store_factory=lambda cdir: store,
        config=FourPassIngestionConfig(resume=True),
        progress_reporter=reporter,
    )

    res = runner.ingest_case(normalize_benchmark_case(case), output_dir=tmp_path)
    assert res.processed_count == 1
    assert res.skipped_count == 0
    assert res.failed_count == 0
    assert res.metrics["pass3_proposed"] == 2
    assert res.metrics["pass3_canonical_root_rewrites"] == 1
    assert res.metrics["pass4_final_tags"] == 1
    # Caller immutability: pipeline metrics dictionary must not be mutated
    assert turn_res.metrics == metrics_snapshot

    # Verify sidecar was created and contains ONLY mapping and pruning in exact order
    audit_dir = tmp_path / ".ingestion_audit"
    h = hashlib.sha256(b"int-extract-1").hexdigest()
    audit_file = audit_dir / f"{h}.json"
    assert audit_file.is_file()

    audit_bytes = audit_file.read_bytes()
    assert b"TOP_SECRET_DIAGNOSTIC_PROMPT_DO_NOT_LEAK" not in audit_bytes
    assert b"RAW_SOURCE_DOCUMENT_CONTENT" not in audit_bytes
    assert b"raw_prompt_secret" not in audit_bytes
    assert b"source_evidence_raw" not in audit_bytes

    audit_data = json.loads(audit_bytes.decode("utf-8"))
    assert tuple(audit_data["metrics"].keys()) == ("mapping", "pruning")
    assert "extraction" not in audit_data["metrics"]

    # Verify audit validates cleanly via load_decision_audit
    assert load_decision_audit is not None, "load_decision_audit is absent"
    loaded = load_decision_audit(
        audit_file,
        expected_benchmark="test_extract_bm",
        expected_case_id="case_extract_01",
        expected_interaction_id="int-extract-1",
        expected_note_prefix="2026-01-01-001-",
    )
    assert tuple(loaded["metrics"].keys()) == ("mapping", "pruning")

    # Verify resume re-uses sidecar without invoking pipeline and aggregates exact metrics once
    mock_pipeline.process_turn.reset_mock()
    reporter_resume = _SpyReporter()
    runner_resume = FourPassCaseRunner(
        pipeline_factory=lambda **kwargs: mock_pipeline,
        store_factory=lambda cdir: store,
        config=FourPassIngestionConfig(resume=True),
        progress_reporter=reporter_resume,
    )
    res_resume = runner_resume.ingest_case(normalize_benchmark_case(case), output_dir=tmp_path)
    mock_pipeline.process_turn.assert_not_called()
    assert res_resume.processed_count == 1
    assert res_resume.skipped_count == 1
    assert res_resume.metrics == res.metrics
    assert turn_res.metrics == metrics_snapshot


def test_phase6_committed_note_never_allows_uncommitted_replace_on_resume_false(tmp_path: Path, monkeypatch):
    """Prove that when a committed note exists and resume=False, the runner never passes

    allow_replace_uncommitted=True to the atomic audit writer.
    """
    interaction = BenchmarkInteraction(
        interaction_id="int-committed-1",
        source_id="src-1",
        user_text="Committed turn",
        assistant_text="Assistant response",
        occurred_at=datetime(2026, 1, 1, 12, 0),
        note_date=date(2026, 1, 1),
    )
    case = BenchmarkCase(
        benchmark="test_bm",
        case_id="case_01",
        display_name="Case 01",
        interactions=(interaction,),
    )

    # Pre-create committed note on disk
    note_file = tmp_path / "2026-01-01-001-note.md"
    note_file.write_text("committed note markdown", encoding="utf-8")
    orig_note_bytes = note_file.read_bytes()

    # Pre-create sidecar on disk with initial content
    audit_dir = tmp_path / ".ingestion_audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256(b"int-committed-1").hexdigest()
    audit_file = audit_dir / f"{h}.json"
    initial_audit = _make_valid_sidecar_fixture()
    initial_audit["interaction_id"] = "int-committed-1"
    audit_file.write_text(json.dumps(initial_audit), encoding="utf-8")
    orig_audit_bytes = audit_file.read_bytes()

    write_flags = []
    if write_decision_audit_atomic is not None:
        real_write = write_decision_audit_atomic
        def spy_write(*args, **kwargs):
            write_flags.append(kwargs.get("allow_replace_uncommitted", False))
            return real_write(*args, **kwargs)
        monkeypatch.setattr("src.methods.tag_graph.ingestion.runtime.write_decision_audit_atomic", spy_write)

    mock_pipeline = MagicMock()
    mock_pipeline.process_turn.return_value = _make_phase6_turn_result(empty_pruning=True)
    reporter = _SpyReporter()

    store = FakeStore(tmp_path)
    runner = FourPassCaseRunner(
        pipeline_factory=lambda **kwargs: mock_pipeline,
        store_factory=lambda cdir: store,
        config=FourPassIngestionConfig(resume=False),
        progress_reporter=reporter,
    )

    # When resume=False and a committed note exists, allow_replace_uncommitted must be False
    # and writer will reject overwriting the existing audit with different content
    with pytest.raises(_runner_err_type()):
        runner.ingest_case(normalize_benchmark_case(case), output_dir=tmp_path)

    # Pipeline was called once because resume=False
    assert mock_pipeline.process_turn.call_count == 1
    # Primary mutation was aborted before remember_turn
    assert len(store.remember_calls) == 0
    # Zero completion events
    assert len(reporter.completed_interactions) == 0
    assert len(reporter.completed_cases) == 0
    # allow_replace_uncommitted must be strictly False (never True) when note exists
    assert write_flags == [False]
    # Both original note and sidecar remain byte-identical
    assert note_file.read_bytes() == orig_note_bytes
    assert audit_file.read_bytes() == orig_audit_bytes


@pytest.mark.parametrize(
    "case_id, metrics_factory, has_memory_worthy_content, stage_status_override",
    [
        ("metrics_not_a_mapping", lambda: 123, True, None),
        ("metrics_string_not_a_mapping", lambda: "invalid", True, None),
        ("mapping_stage_not_a_mapping", lambda: {"mapping": 123, "pruning": {}}, True, None),
        ("pruning_stage_not_a_mapping", lambda: {"mapping": {}, "pruning": "invalid"}, True, None),
        ("memory_worthy_missing_mapping", lambda: {"pruning": _make_phase6_turn_result().metrics["pruning"]}, True, None),
        ("memory_worthy_missing_pruning", lambda: {"mapping": _make_phase6_turn_result().metrics["mapping"]}, True, None),
        ("only_mapping_present_memory_unworthy", lambda: {"mapping": _make_phase6_turn_result().metrics["mapping"]}, False, {"mapping": "skip", "pruning": "skip"}),
        ("only_pruning_present_memory_unworthy", lambda: {"pruning": _make_phase6_turn_result().metrics["pruning"]}, False, {"mapping": "skip", "pruning": "skip"}),
        ("absent_stages_memory_unworthy_not_skipped", lambda: {}, False, {"mapping": "LIVE", "pruning": "skip"}),
    ],
    ids=[
        "metrics_not_a_mapping",
        "metrics_string_not_a_mapping",
        "mapping_stage_not_a_mapping",
        "pruning_stage_not_a_mapping",
        "memory_worthy_missing_mapping",
        "memory_worthy_missing_pruning",
        "only_mapping_present_memory_unworthy",
        "only_pruning_present_memory_unworthy",
        "absent_stages_memory_unworthy_not_skipped",
    ],
)
def test_phase6_invalid_pipeline_metrics_fail_closed(
    tmp_path: Path,
    monkeypatch,
    case_id: str,
    metrics_factory,
    has_memory_worthy_content: bool,
    stage_status_override,
):
    """Prove that invalid/malformed live pipeline results or incomplete metric stage combinations

    fail closed before writing audit, remembering turn, emitting completion events, or aggregating metrics.
    Classification: Coverage completion for the already-approved strict, fail-closed Phase 6 audit-metric boundary.
    """
    interaction = BenchmarkInteraction(
        interaction_id="int-invalid-metrics-1",
        source_id="src-1",
        user_text="User message",
        assistant_text="Assistant response",
        occurred_at=datetime(2026, 1, 1, 12, 0),
        note_date=date(2026, 1, 1),
    )
    case = BenchmarkCase(
        benchmark="test_bm",
        case_id="case_invalid_01",
        display_name="Case Invalid 01",
        interactions=(interaction,),
    )

    base_turn_res = _make_phase6_turn_result()
    stage_status = base_turn_res.stage_status
    if stage_status_override:
        stage_status = replace(stage_status, **stage_status_override)

    turn_res = replace(
        base_turn_res,
        has_memory_worthy_content=has_memory_worthy_content,
        stage_status=stage_status,
        metrics=metrics_factory(),
    )

    metrics_snapshot = copy.deepcopy(turn_res.metrics)

    write_calls = []
    if write_decision_audit_atomic is not None:
        real_write = write_decision_audit_atomic
        def spy_write(*args, **kwargs):
            write_calls.append(kwargs)
            return real_write(*args, **kwargs)
        monkeypatch.setattr("src.methods.tag_graph.ingestion.runtime.write_decision_audit_atomic", spy_write)

    mock_pipeline = MagicMock()
    mock_pipeline.process_turn.return_value = turn_res
    reporter = _SpyReporter()

    store = FakeStore(tmp_path)
    runner = FourPassCaseRunner(
        pipeline_factory=lambda **kwargs: mock_pipeline,
        store_factory=lambda cdir: store,
        config=FourPassIngestionConfig(resume=True),
        progress_reporter=reporter,
    )

    # Ingestion must raise ValueError before writing audit
    with pytest.raises((ValueError, _runner_err_type())):
        runner.ingest_case(normalize_benchmark_case(case), output_dir=tmp_path)

    # Invariants assertion
    assert write_calls == [], "write_decision_audit_atomic must not be called"
    assert len(store.remember_calls) == 0, "store.remember_turn must not be called"
    assert not (tmp_path / ".ingestion_audit").exists(), "no audit directory or sidecar must be created"
    assert len(list(tmp_path.glob("*.md"))) == 0, "no note file must be created"
    assert len(reporter.completed_interactions) == 0, "no interaction_completed event must be emitted"
    assert len(reporter.completed_cases) == 0, "no case_completed event must be emitted"
    assert turn_res.metrics == metrics_snapshot, "caller-owned TurnIngestionResult metrics must remain unchanged"


def test_phase6_candidate_free_skipped_stages_metrics_projection(tmp_path: Path):
    """Prove that legitimate candidate-free results (has_memory_worthy_content=False with

    mapping and pruning stage_status='skip') project to fresh {"mapping": {}, "pruning": {}},
    exclude extraction diagnostics from sidecar bytes, commit note and audit normally, and
    aggregate zero semantic metrics exactly once on live run and resume.
    Classification: Coverage completion for the already-approved strict, fail-closed Phase 6 audit-metric boundary.
    """
    interaction = BenchmarkInteraction(
        interaction_id="int-cand-free-1",
        source_id="src-1",
        user_text="Non memory worthy text",
        assistant_text="Assistant response",
        occurred_at=datetime(2026, 1, 1, 12, 0),
        note_date=date(2026, 1, 1),
    )
    case = BenchmarkCase(
        benchmark="test_cand_free_bm",
        case_id="case_cand_free_01",
        display_name="Case Candidate Free 01",
        interactions=(interaction,),
    )

    base_turn_res = _make_phase6_turn_result(empty_pruning=True)
    turn_res = replace(
        base_turn_res,
        has_memory_worthy_content=False,
        stage_status=replace(base_turn_res.stage_status, mapping="skip", pruning="skip"),
        metrics={
            "extraction": {
                "user_concepts": 0,
                "assistant_concepts": 0,
                "secret_diag": "SENSITIVE_EXTRACTION_DIAGNOSTIC",
            }
        },
    )
    metrics_snapshot = copy.deepcopy(turn_res.metrics)

    mock_pipeline = MagicMock()
    mock_pipeline.process_turn.return_value = turn_res
    reporter = _SpyReporter()

    store = FakeStore(tmp_path)
    runner = FourPassCaseRunner(
        pipeline_factory=lambda **kwargs: mock_pipeline,
        store_factory=lambda cdir: store,
        config=FourPassIngestionConfig(resume=True, candidate_free_tag="system/no_memory_worthy_content"),
        progress_reporter=reporter,
    )

    res = runner.ingest_case(normalize_benchmark_case(case), output_dir=tmp_path)
    assert res.processed_count == 1
    assert res.skipped_count == 0
    assert res.failed_count == 0
    # Candidate-free increment turns_zero_surviving_tags
    assert res.metrics["turns_zero_surviving_tags"] == 1
    assert res.metrics["pass3_proposed"] == 0
    assert res.metrics["pass4_final_tags"] == 0
    assert turn_res.metrics == metrics_snapshot

    # Sidecar created and contains empty mapping and pruning
    audit_dir = tmp_path / ".ingestion_audit"
    h = hashlib.sha256(b"int-cand-free-1").hexdigest()
    audit_file = audit_dir / f"{h}.json"
    assert audit_file.is_file()

    audit_bytes = audit_file.read_bytes()
    assert b"SENSITIVE_EXTRACTION_DIAGNOSTIC" not in audit_bytes
    assert b"extraction" not in audit_bytes

    audit_data = json.loads(audit_bytes.decode("utf-8"))
    assert tuple(audit_data["metrics"].keys()) == ("mapping", "pruning")
    assert audit_data["metrics"]["mapping"] == {}
    assert audit_data["metrics"]["pruning"] == {}
    assert audit_data["memory_worthy"] is False

    # Resume aggregates zero semantic metrics exactly once
    mock_pipeline.process_turn.reset_mock()
    reporter_resume = _SpyReporter()
    runner_resume = FourPassCaseRunner(
        pipeline_factory=lambda **kwargs: mock_pipeline,
        store_factory=lambda cdir: store,
        config=FourPassIngestionConfig(resume=True, candidate_free_tag="system/no_memory_worthy_content"),
        progress_reporter=reporter_resume,
    )
    res_resume = runner_resume.ingest_case(normalize_benchmark_case(case), output_dir=tmp_path)
    mock_pipeline.process_turn.assert_not_called()
    assert res_resume.processed_count == 1
    assert res_resume.skipped_count == 1
    assert res_resume.metrics == res.metrics
    assert turn_res.metrics == metrics_snapshot
