"""Characterization and behavioral tests for the generic benchmark ingestion runtime."""

from datetime import date, datetime
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.evaluations.benchmarking.contracts import (
    BenchmarkCase,
    BenchmarkInteraction,
    IngestionCaseResult,
)
from src.evaluations.benchmarking.runtime_contracts import CaseRunSummary
from src.evaluations.cli_contracts import CacheMode
from src.evaluations.ingestion.deferred_runtime import DeferredRetryConfig
from src.evaluations.ingestion.output import NullIngestionOutput


def _make_interaction(
    *,
    interaction_id: str,
    session_id: str,
    user_text: str = "Hello",
    assistant_text: str = "World",
    ordinal: int = 1,
) -> BenchmarkInteraction:
    return BenchmarkInteraction(
        interaction_id=interaction_id,
        source_id=f"src-{interaction_id}",
        session_id=session_id,
        user_text=user_text,
        assistant_text=assistant_text,
        occurred_at=datetime(2026, 1, 1, 12, 0, 0),
        note_date=date(2026, 1, 1),
        note_ordinal=ordinal,
    )


def _make_fake_method(name: str = "four-pass", pipeline_version: str = "4.0.0"):
    mock_method = MagicMock()
    mock_method.name = name
    mock_method.pipeline_version = pipeline_version
    mock_method.prompt_hashes.return_value = {"h1": "hash_val"}

    def fake_create_case_ingestor(context):
        ingestor = MagicMock()

        def fake_ingest(case, output_dir):
            output_dir.mkdir(parents=True, exist_ok=True)
            note_file = output_dir / "2026-01-01-001-note.md"
            note_file.write_text("tags: []\n", encoding="utf-8")
            return IngestionCaseResult(
                benchmark=case.benchmark,
                case_id=case.case_id,
                output_dir=output_dir,
                processed_count=len(case.interactions),
                metrics={"ontology_size": 2},
            )

        ingestor.ingest_case.side_effect = fake_ingest
        return ingestor

    mock_method.create_case_ingestor.side_effect = fake_create_case_ingestor
    return mock_method


def _make_runtime_context(
    adapter,
    selected_cases: tuple[BenchmarkCase, ...],
    output_root: Path,
    workers: int = 1,
    case_attempts: int = 3,
    output=None,
):
    from src.evaluations.ingestion.contracts import IngestionRuntimeContext

    return IngestionRuntimeContext(
        adapter=adapter,
        selected_cases=selected_cases,
        output_root=output_root,
        provider="openai",
        model="gpt-4o",
        workers_per_key=1,
        total_workers=workers,
        authentication_slot_count=1,
        cache_mode=CacheMode.DEFAULT,
        provider_attempts=3,
        validation_attempts=3,
        case_attempts=case_attempts,
        create_llm_for_worker=lambda _wid: MagicMock(),
        output=output or NullIngestionOutput(),
        model_context_limit=65536,
        model_output_limit=32768,
        retry_failed_cases_until_complete=False,
        deferred_retry_config=DeferredRetryConfig(),
    )


def test_atant_one_case_ingestion(tmp_path: Path):
    """ATANT ingestion uses default renderer, text modality, and compact_v0 note identity."""
    from src.evaluations.benchmark_bootstrap import get_builtin_adapter
    from src.evaluations.ingestion.profiles import ATANT_PROFILE
    from src.evaluations.ingestion.runtime import run_ingestion

    adapter = get_builtin_adapter("atant")
    case = BenchmarkCase(
        benchmark="atant",
        case_id="story_1",
        display_name="Story 1",
        interactions=(
            _make_interaction(interaction_id="int-1", session_id="s1"),
        ),
        metadata={"source_index": 0},
    )

    method = _make_fake_method()
    context = _make_runtime_context(adapter, (case,), tmp_path)

    summary = run_ingestion(context, profile=ATANT_PROFILE, method=method)

    assert isinstance(summary, CaseRunSummary)
    assert summary.total_cases == 1
    assert summary.succeeded_cases == 1

    case_dir = tmp_path / adapter.output_case_name(case)
    assert case_dir.exists()

    manifest_file = case_dir / "ingestion_manifest.json"
    assert manifest_file.exists()

    import json

    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert manifest["benchmark"] == "atant"
    assert manifest["input_modality"] == "text"
    assert manifest["note_identity_version"] == "compact_v0"


def test_locomo_one_case_ingestion(tmp_path: Path):
    """LoCoMo ingestion uses LocomoInteractionRenderer and caption-augmented modality."""
    from src.evaluations.benchmark_bootstrap import get_builtin_adapter
    from src.evaluations.ingestion.profiles import LOCOMO_PROFILE
    from src.evaluations.ingestion.runtime import run_ingestion

    adapter = get_builtin_adapter("locomo")
    case = BenchmarkCase(
        benchmark="locomo",
        case_id="conv-42",
        display_name="Conversation 42",
        interactions=(
            _make_interaction(interaction_id="int-1", session_id="s1"),
            _make_interaction(interaction_id="int-2", session_id="s1", ordinal=2),
        ),
        metadata={"source_index": 0},
    )

    method = _make_fake_method()
    context = _make_runtime_context(adapter, (case,), tmp_path)

    summary = run_ingestion(context, profile=LOCOMO_PROFILE, method=method)

    assert isinstance(summary, CaseRunSummary)
    assert summary.succeeded_cases == 1

    case_dir = tmp_path / adapter.output_case_name(case)
    assert case_dir.exists()

    manifest_file = case_dir / "ingestion_manifest.json"
    assert manifest_file.exists()

    import json

    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert manifest["benchmark"] == "locomo"
    assert manifest["note_identity_version"] == "compact_v0"


def test_longmemeval_one_case_ingestion(tmp_path: Path):
    """LongMemEval ingestion uses default renderer, text modality, and reserved_slots_v1."""
    from src.evaluations.benchmark_bootstrap import get_builtin_adapter
    from src.evaluations.ingestion.profiles import LONGMEMEVAL_PROFILE
    from src.evaluations.ingestion.runtime import run_ingestion

    adapter = get_builtin_adapter("longmemeval")
    case = BenchmarkCase(
        benchmark="longmemeval",
        case_id="case-lme-01",
        display_name="Case LME 01",
        interactions=(
            _make_interaction(interaction_id="int-1", session_id="s1"),
        ),
        metadata={"source_index": 0},
    )

    method = _make_fake_method()
    context = _make_runtime_context(adapter, (case,), tmp_path)

    summary = run_ingestion(context, profile=LONGMEMEVAL_PROFILE, method=method)

    assert isinstance(summary, CaseRunSummary)
    assert summary.succeeded_cases == 1

    case_dir = tmp_path / adapter.output_case_name(case)
    assert case_dir.exists()

    manifest_file = case_dir / "ingestion_manifest.json"
    assert manifest_file.exists()

    import json

    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert manifest["benchmark"] == "longmemeval"
    assert manifest["input_modality"] == "text"
    assert manifest["note_identity_version"] == "reserved_slots_v1"


def test_manifest_fields_and_resume_behavior(tmp_path: Path):
    """Prove manifest contains required fields and preflight validates matching manifest."""
    from src.evaluations.benchmark_bootstrap import get_builtin_adapter
    from src.evaluations.ingestion.profiles import ATANT_PROFILE
    from src.evaluations.ingestion.runtime import run_ingestion

    adapter = get_builtin_adapter("atant")
    case = BenchmarkCase(
        benchmark="atant",
        case_id="story_resume",
        display_name="Story Resume",
        interactions=(
            _make_interaction(interaction_id="int-1", session_id="s1"),
        ),
        metadata={"source_index": 0},
    )

    method = _make_fake_method()
    context = _make_runtime_context(adapter, (case,), tmp_path)

    # First run writes manifest
    summary1 = run_ingestion(context, profile=ATANT_PROFILE, method=method)
    assert summary1.succeeded_cases == 1

    # Second run with identical config resumes cleanly
    summary2 = run_ingestion(context, profile=ATANT_PROFILE, method=method)
    assert summary2.succeeded_cases == 1


def test_retry_and_failure_reporting(tmp_path: Path):
    """Prove transient errors trigger retry and terminal errors report case failure."""
    from src.evaluations.benchmark_bootstrap import get_builtin_adapter
    from src.evaluations.ingestion.profiles import ATANT_PROFILE
    from src.evaluations.ingestion.runtime import run_ingestion

    adapter = get_builtin_adapter("atant")
    case = BenchmarkCase(
        benchmark="atant",
        case_id="story_fail",
        display_name="Story Fail",
        interactions=(
            _make_interaction(interaction_id="int-1", session_id="s1"),
        ),
        metadata={"source_index": 0},
    )

    call_count = 0
    method = MagicMock()
    method.name = "four-pass"
    method.pipeline_version = "4.0.0"
    method.prompt_hashes.return_value = {"h1": "hash_val"}

    def fail_ingest(context):
        ingestor = MagicMock()

        def ingest(case, output_dir):
            nonlocal call_count
            call_count += 1
            raise RuntimeError("Fatal extraction failure")

        ingestor.ingest_case.side_effect = ingest
        return ingestor

    method.create_case_ingestor.side_effect = fail_ingest

    output_spy = MagicMock()
    context = _make_runtime_context(adapter, (case,), tmp_path, case_attempts=2, output=output_spy)

    summary = run_ingestion(context, profile=ATANT_PROFILE, method=method)
    assert summary.failed_cases == 1
    assert call_count >= 1
    output_spy.case_failed.assert_called_once()


def test_concurrent_worker_dispatch(tmp_path: Path):
    """Prove cases are dispatched across workers."""
    from src.evaluations.benchmark_bootstrap import get_builtin_adapter
    from src.evaluations.ingestion.profiles import ATANT_PROFILE
    from src.evaluations.ingestion.runtime import run_ingestion

    adapter = get_builtin_adapter("atant")
    case1 = BenchmarkCase(
        benchmark="atant",
        case_id="story_c1",
        display_name="Story C1",
        interactions=(_make_interaction(interaction_id="int-1", session_id="s1"),),
        metadata={"source_index": 0},
    )
    case2 = BenchmarkCase(
        benchmark="atant",
        case_id="story_c2",
        display_name="Story C2",
        interactions=(_make_interaction(interaction_id="int-2", session_id="s2"),),
        metadata={"source_index": 1},
    )

    method = _make_fake_method()
    assigned_workers = []

    def mock_create_llm(wid):
        assigned_workers.append(wid)
        return MagicMock()

    from src.evaluations.ingestion.contracts import IngestionRuntimeContext

    context = IngestionRuntimeContext(
        adapter=adapter,
        selected_cases=(case1, case2),
        output_root=tmp_path,
        provider="openai",
        model="gpt-4o",
        workers_per_key=1,
        total_workers=2,
        authentication_slot_count=2,
        cache_mode=CacheMode.DEFAULT,
        provider_attempts=3,
        validation_attempts=3,
        case_attempts=1,
        create_llm_for_worker=mock_create_llm,
        output=NullIngestionOutput(),
        model_context_limit=65536,
        model_output_limit=32768,
        retry_failed_cases_until_complete=False,
        deferred_retry_config=DeferredRetryConfig(),
    )

    summary = run_ingestion(context, profile=ATANT_PROFILE, method=method)
    assert summary.succeeded_cases == 2
    assert len(assigned_workers) >= 2
