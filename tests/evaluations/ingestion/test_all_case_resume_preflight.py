import copy
import hashlib
import json
from datetime import date, datetime
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from src.evaluations.atant_runtime import run_atant_four_pass_ingestion
from src.evaluations.benchmarking.contracts import BenchmarkCase, BenchmarkInteraction
from src.evaluations.benchmarking.note_identity import format_note_prefix
from src.evaluations.benchmarks.atant import AtantAdapter
from src.evaluations.benchmarks.locomo import LocomoAdapter
from src.evaluations.benchmarks.longmemeval import LongMemEvalAdapter
from src.evaluations.ingestion.decision_audit import (
    DecisionAuditError,
    build_decision_audit,
    write_decision_audit_atomic,
)
from src.evaluations.ingestion.manifest import (
    IngestionManifest,
    compute_config_fingerprint,
    extraction_prompt_hashes,
    write_ingestion_manifest,
)
from src.evaluations.ingestion.specs import IngestionOutput
from src.evaluations.locomo_runtime import run_locomo_ingestion
from src.evaluations.longmemeval_runtime import run_longmemeval_ingestion
from src.methods.tag_graph.ingestion.contracts import FOUR_PASS_PIPELINE_VERSION


class SentinelExecutionReachedError(RuntimeError):
    """Sentinel exception raised after preflight when worker execution boundary is reached."""


def _get_adapter_case_dir(base_out_dir: Path, case: BenchmarkCase) -> Path:
    """Derive benchmark-native case output directory via adapter."""
    if case.benchmark == "atant":
        return base_out_dir / AtantAdapter().output_case_name(case)
    elif case.benchmark == "locomo":
        return base_out_dir / LocomoAdapter().output_case_name(case)
    elif case.benchmark == "longmemeval":
        return base_out_dir / LongMemEvalAdapter().output_case_name(case)
    else:
        raise ValueError(f"Unknown benchmark {case.benchmark}")


def _invoke_benchmark_runtime(
    benchmark_name: str,
    cases_to_run: list[BenchmarkCase],
    base_out_dir: Path,
    create_llm_for_worker: Any,
    provider: str = "openai",
    model: str = "gpt-4o",
    workers: int = 1,
    model_context_limit: int = 65536,
    model_output_limit: int = 32768,
    retry_failed_cases_until_complete: bool = False,
    output: IngestionOutput | None = None,
) -> Any:
    """Invoke public benchmark ingestion runtime entrypoint with explicit capability limits and model identity."""
    rendering_mode = "speaker_caption" if benchmark_name == "locomo" else "default"
    if benchmark_name == "locomo":
        return run_locomo_ingestion(
            cases_to_run=cases_to_run,
            base_out_dir=base_out_dir,
            create_llm_for_worker=create_llm_for_worker,
            provider=provider,
            model=model,
            workers=workers,
            rendering_mode=rendering_mode,
            model_context_limit=model_context_limit,
            model_output_limit=model_output_limit,
            retry_failed_cases_until_complete=retry_failed_cases_until_complete,
            output=output,
        )
    elif benchmark_name == "atant":
        return run_atant_four_pass_ingestion(
            cases_to_run=cases_to_run,
            base_out_dir=base_out_dir,
            create_llm_for_worker=create_llm_for_worker,
            provider=provider,
            model=model,
            workers=workers,
            model_context_limit=model_context_limit,
            model_output_limit=model_output_limit,
            retry_failed_cases_until_complete=retry_failed_cases_until_complete,
            output=output,
        )
    elif benchmark_name == "longmemeval":
        return run_longmemeval_ingestion(
            cases_to_run=cases_to_run,
            base_out_dir=base_out_dir,
            create_llm_for_worker=create_llm_for_worker,
            provider=provider,
            model=model,
            workers=workers,
            model_context_limit=model_context_limit,
            model_output_limit=model_output_limit,
            retry_failed_cases_until_complete=retry_failed_cases_until_complete,
            output=output,
        )
    else:
        raise ValueError(f"Unknown benchmark {benchmark_name}")


def _snapshot_dir_and_files(dir_path: Path) -> dict[str, bytes | None]:
    """Capture both directory structure (including empty dirs) and exact file contents."""
    if not dir_path.exists():
        return {}
    snapshot: dict[str, bytes | None] = {}
    for p in sorted(dir_path.rglob("*")):
        rel_path = str(p.relative_to(dir_path))
        if p.is_dir():
            snapshot[rel_path] = None
        elif p.is_file():
            snapshot[rel_path] = p.read_bytes()
    return snapshot


def _create_valid_interaction(
    interaction_id: str = "int-001",
    session_id: str = "s1",
    note_ordinal: int = 1,
) -> BenchmarkInteraction:
    return BenchmarkInteraction(
        interaction_id=interaction_id,
        source_id=f"src-{interaction_id}",
        user_text="User test message content.",
        assistant_text="Assistant test response message.",
        occurred_at=datetime(2026, 1, 1, 0, 0, 0),
        note_date=date(2026, 1, 1),
        session_id=session_id,
        note_ordinal=note_ordinal,
    )


def _create_valid_case(
    benchmark: str = "locomo",
    case_id: str = "conv-30",
    interactions: tuple[BenchmarkInteraction, ...] | None = None,
    source_index: int = 0,
) -> BenchmarkCase:
    if interactions is None:
        interactions = (_create_valid_interaction(),)
    return BenchmarkCase(
        benchmark=benchmark,
        case_id=case_id,
        display_name=f"Test Case {case_id}",
        interactions=interactions,
        metadata={"source_index": source_index},
    )


def _get_benchmark_manifest_metadata(benchmark: str) -> tuple[str, str, str]:
    """Return (rendering_mode, input_modality, note_identity_version) per benchmark contract."""
    if benchmark == "locomo":
        return ("speaker_caption", "caption-augmented-text", "compact_v0")
    elif benchmark == "atant":
        return ("default", "text", "compact_v0")
    elif benchmark == "longmemeval":
        return ("default", "text", "reserved_slots_v1")
    else:
        raise ValueError(f"Unknown benchmark {benchmark}")


def _build_valid_manifest_dict(benchmark: str, case_id: str) -> dict[str, Any]:
    """Build a completely valid serialized manifest dictionary for a benchmark."""
    rendering_mode, input_modality, note_identity_version = _get_benchmark_manifest_metadata(benchmark)
    p_hashes = extraction_prompt_hashes()
    config_data = {
        "provider": "openai",
        "model": "gpt-4o",
        "rendering_mode": rendering_mode,
        "prompt_hashes": p_hashes,
        "note_identity_version": note_identity_version,
        "model_context_limit": 65536,
        "model_output_limit": 32768,
    }
    c_fingerprint = compute_config_fingerprint(config_data)
    return {
        "manifest_version": 2,
        "benchmark": benchmark,
        "case_id": case_id,
        "ingestion_mode": "four-pass",
        "rendering_mode": rendering_mode,
        "input_modality": input_modality,
        "pipeline_version": FOUR_PASS_PIPELINE_VERSION,
        "prompt_hashes": p_hashes,
        "provider": "openai",
        "model": "gpt-4o",
        "config_fingerprint": c_fingerprint,
        "note_identity_version": note_identity_version,
    }


def _write_manifest_dict(case_dir: Path, manifest_dict: dict[str, Any]) -> None:
    """Write raw manifest dictionary to case_dir/ingestion_manifest.json."""
    (case_dir / "ingestion_manifest.json").write_text(
        json.dumps(manifest_dict, indent=2), encoding="utf-8"
    )


def _write_valid_manifest(case_dir: Path, benchmark: str, case_id: str) -> dict[str, Any]:
    """Write a completely valid four-pass manifest to case_dir/ingestion_manifest.json."""
    m_dict = _build_valid_manifest_dict(benchmark, case_id)
    _write_manifest_dict(case_dir, m_dict)
    return m_dict


def _create_valid_phase6_sidecar_dict(
    benchmark: str = "locomo",
    case_id: str = "conv-30",
    interaction_id: str = "int-001",
    note_prefix: str = "2026-01-01-001-",
    pipeline_version: str = FOUR_PASS_PIPELINE_VERSION,
) -> dict[str, Any]:
    """Construct minimal valid candidate-free Phase 6 decision audit dictionary."""
    audit = build_decision_audit(
        benchmark=benchmark,
        case_id=case_id,
        interaction_id=interaction_id,
        note_prefix=note_prefix,
        memory_worthy=False,
        stage_status={
            "user_concepts": "skip",
            "assistant_concepts": "skip",
            "mapping": "skip",
            "pruning": "skip",
        },
        metrics={
            "mapping": {},
            "pruning": {},
        },
    )
    audit["pipeline_version"] = pipeline_version
    return audit


def _write_valid_phase6_sidecar(
    case_dir: Path,
    benchmark: str = "locomo",
    case_id: str = "conv-30",
    interaction_id: str = "int-001",
    note_prefix: str = "2026-01-01-001-",
    pipeline_version: str = FOUR_PASS_PIPELINE_VERSION,
) -> dict[str, Any]:
    audit_dict = _create_valid_phase6_sidecar_dict(
        benchmark=benchmark,
        case_id=case_id,
        interaction_id=interaction_id,
        note_prefix=note_prefix,
        pipeline_version=pipeline_version,
    )
    write_decision_audit_atomic(case_dir, audit_dict)
    return audit_dict


def _write_raw_sidecar_bytes(case_dir: Path, interaction_id: str, content: str) -> Path:
    audit_dir = case_dir / ".ingestion_audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    sha = hashlib.sha256(interaction_id.encode("utf-8")).hexdigest()
    sidecar_path = audit_dir / f"{sha}.json"
    sidecar_path.write_text(content, encoding="utf-8")
    return sidecar_path


# ==============================================================================
# GROUP A: Single-case Manifest Preflight Boundary
# ==============================================================================

@pytest.mark.parametrize(
    "benchmark_name, case_id, defect_type, has_notes, expected_exception, err_pattern",
    [
        ("locomo", "conv-30", "incompatible_manifest_version", True, ValueError, r"(?i)manifest[ _-]?version|version"),
        ("locomo", "conv-30", "incompatible_benchmark", True, ValueError, r"(?i)benchmark"),
        ("locomo", "conv-30", "incompatible_case_id", True, ValueError, r"(?i)case[ _-]?id"),
        ("locomo", "conv-30", "incompatible_ingestion_mode", True, ValueError, r"(?i)ingestion[ _-]?mode"),
        ("locomo", "conv-30", "incompatible_provider", True, ValueError, r"(?i)provider"),
        ("locomo", "conv-30", "incompatible_model", True, ValueError, r"(?i)model"),
        ("locomo", "conv-30", "incompatible_pipeline_version", True, ValueError, r"(?i)pipeline[ _-]?version"),
        ("locomo", "conv-30", "incompatible_prompt_hashes", True, ValueError, r"(?i)prompt[ _-]?hashes"),
        ("locomo", "conv-30", "incompatible_prompt_hashes_missing_key", True, ValueError, r"(?i)prompt[ _-]?hashes"),
        ("locomo", "conv-30", "incompatible_config_fingerprint", True, ValueError, r"(?i)config[ _-]?fingerprint|fingerprint"),
        ("locomo", "conv-30", "incompatible_note_identity_version", True, ValueError, r"(?i)note[ _-]?identity[ _-]?version|identity"),
        ("locomo", "conv-30", "incompatible_rendering_mode", True, ValueError, r"(?i)rendering[ _-]?mode"),
        ("locomo", "conv-30", "incompatible_input_modality", True, ValueError, r"(?i)input[ _-]?modality"),
        ("locomo", "conv-30", "malformed_manifest_json", True, ValueError, r"(?i)manifest|json"),
        ("locomo", "conv-30", "notes_present_manifest_missing", True, ValueError, r"(?i)manifest"),
        ("locomo", "conv-30", "incompatible_manifest_no_notes", False, ValueError, r"(?i)pipeline[ _-]?version|manifest"),
        ("atant", "1", "incompatible_pipeline_version", True, ValueError, r"(?i)pipeline[ _-]?version"),
        ("atant", "1", "incompatible_prompt_hashes", True, ValueError, r"(?i)prompt[ _-]?hashes"),
        ("atant", "1", "notes_present_manifest_missing", True, ValueError, r"(?i)manifest"),
        ("longmemeval", "case_01", "incompatible_pipeline_version", True, ValueError, r"(?i)pipeline[ _-]?version"),
        ("longmemeval", "case_01", "incompatible_prompt_hashes", True, ValueError, r"(?i)prompt[ _-]?hashes"),
        ("longmemeval", "case_01", "manifest_identity_mismatch", True, ValueError, r"(?i)note[ _-]?identity[ _-]?version|identity"),
    ],
    ids=[
        "locomo-incompatible_manifest_version",
        "locomo-incompatible_benchmark",
        "locomo-incompatible_case_id",
        "locomo-incompatible_ingestion_mode",
        "locomo-incompatible_provider",
        "locomo-incompatible_model",
        "locomo-incompatible_pipeline_version",
        "locomo-incompatible_prompt_hashes",
        "locomo-incompatible_prompt_hashes_missing_key",
        "locomo-incompatible_config_fingerprint",
        "locomo-incompatible_note_identity_version",
        "locomo-incompatible_rendering_mode",
        "locomo-incompatible_input_modality",
        "locomo-malformed_manifest_json",
        "locomo-notes_present_manifest_missing",
        "locomo-incompatible_manifest_no_notes",
        "atant-incompatible_pipeline_version",
        "atant-incompatible_prompt_hashes",
        "atant-notes_present_manifest_missing",
        "longmemeval-incompatible_pipeline_version",
        "longmemeval-incompatible_prompt_hashes",
        "longmemeval-manifest_identity_mismatch",
    ],
)
def test_phase7a_single_case_incompatibility_precedes_mutation(
    tmp_path: Path,
    benchmark_name: str,
    case_id: str,
    defect_type: str,
    has_notes: bool,
    expected_exception: type[Exception],
    err_pattern: str,
):
    """Prove single-case manifest defects fail preflight through public runtime entrypoint before any mutation.

    Uses isolated manifest mutations (retaining original valid fingerprint to isolate each single defect).
    Validates zero calls to pipeline factory, store factory, worker executor, progress creation, or manifest/note/audit writes,
    and zero progress events (including run_started).
    """
    base_out_dir = tmp_path / "base_out"
    base_out_dir.mkdir(parents=True, exist_ok=True)

    case_obj = _create_valid_case(benchmark=benchmark_name, case_id=case_id)
    case_dir = _get_adapter_case_dir(base_out_dir, case_obj)
    case_dir.mkdir(parents=True, exist_ok=True)

    note_prefix = format_note_prefix(date(2026, 1, 1), 1)

    if has_notes:
        note_file = case_dir / f"{note_prefix}note.md"
        note_file.write_text("Existing note content", encoding="utf-8")

        _write_valid_phase6_sidecar(
            case_dir=case_dir,
            benchmark=benchmark_name,
            case_id=case_id,
            interaction_id="int-001",
            note_prefix=note_prefix,
        )

    if defect_type == "notes_present_manifest_missing":
        pass  # Manifest intentionally omitted
    elif defect_type == "malformed_manifest_json":
        (case_dir / "ingestion_manifest.json").write_text("{invalid_manifest_json_content", encoding="utf-8")
    else:
        m_dict = _build_valid_manifest_dict(benchmark_name, case_id)

        if defect_type == "incompatible_manifest_version":
            m_dict["manifest_version"] = 1
        elif defect_type == "incompatible_benchmark":
            m_dict["benchmark"] = "atant" if benchmark_name == "locomo" else "locomo"
        elif defect_type == "incompatible_case_id":
            m_dict["case_id"] = "conv-999"
        elif defect_type == "incompatible_ingestion_mode":
            m_dict["ingestion_mode"] = "legacy"
        elif defect_type == "incompatible_provider":
            m_dict["provider"] = "anthropic"
        elif defect_type == "incompatible_model":
            m_dict["model"] = "claude-3-5-sonnet"
        elif defect_type == "incompatible_pipeline_version":
            m_dict["pipeline_version"] = "four_pass_v0"
        elif defect_type == "incompatible_prompt_hashes":
            m_dict["prompt_hashes"] = dict(m_dict["prompt_hashes"])
            m_dict["prompt_hashes"]["user"] = "bad_hash_12345"
        elif defect_type == "incompatible_prompt_hashes_missing_key":
            m_dict["prompt_hashes"] = dict(m_dict["prompt_hashes"])
            m_dict["prompt_hashes"].pop("user", None)
        elif defect_type == "incompatible_config_fingerprint":
            m_dict["config_fingerprint"] = "bad_fingerprint_12345"
        elif defect_type == "incompatible_note_identity_version":
            m_dict["note_identity_version"] = "reserved_slots_v1" if benchmark_name != "longmemeval" else "compact_v0"
        elif defect_type == "incompatible_rendering_mode":
            m_dict["rendering_mode"] = "default"
        elif defect_type == "incompatible_input_modality":
            m_dict["input_modality"] = "text"
        elif defect_type == "manifest_identity_mismatch":
            if benchmark_name == "longmemeval":
                m_dict["note_identity_version"] = "compact_v0"
            else:
                m_dict["rendering_mode"] = "default"
        elif defect_type == "incompatible_manifest_no_notes":
            m_dict["pipeline_version"] = "four_pass_v0"

        _write_manifest_dict(case_dir, m_dict)

    snapshot_before = _snapshot_dir_and_files(tmp_path)

    runtime_module_name = f"src.evaluations.{benchmark_name}_runtime"
    if benchmark_name == "atant":
        runtime_module_name = "src.evaluations.atant_runtime"

    dummy_llm = MagicMock()
    dummy_llm.model_name = "gpt-4o"
    dummy_llm.model = "gpt-4o"

    output_spy = MagicMock(spec=IngestionOutput)

    with patch(f"{runtime_module_name}.create_case_ingestion_pipeline") as mock_pipeline_factory, \
         patch(f"{runtime_module_name}.FileTagGraphStore") as mock_store_factory, \
         patch(f"{runtime_module_name}.run_cases_concurrently", side_effect=SentinelExecutionReachedError("Reached worker boundary")) as mock_concurrent, \
         patch(f"{runtime_module_name}.run_cases_until_complete", side_effect=SentinelExecutionReachedError("Reached worker boundary")) as mock_until_complete, \
         patch("src.evaluations.ingestion.manifest.write_ingestion_manifest") as mock_manifest_write, \
         patch("src.evaluations.ingestion.decision_audit.write_decision_audit_atomic") as mock_audit_write, \
         patch("concurrent.futures.ThreadPoolExecutor.submit") as mock_executor_submit:

        with pytest.raises(expected_exception, match=err_pattern):
            _invoke_benchmark_runtime(
                benchmark_name=benchmark_name,
                cases_to_run=[case_obj],
                base_out_dir=base_out_dir,
                create_llm_for_worker=lambda _id: dummy_llm,
                provider="openai",
                workers=1,
                output=output_spy,
            )

        mock_pipeline_factory.assert_not_called()
        mock_store_factory.assert_not_called()
        mock_concurrent.assert_not_called()
        mock_until_complete.assert_not_called()
        mock_manifest_write.assert_not_called()
        mock_audit_write.assert_not_called()
        mock_executor_submit.assert_not_called()
        assert output_spy.mock_calls == [], "Expected zero output/progress calls for invalid selection"

    snapshot_after = _snapshot_dir_and_files(tmp_path)
    assert snapshot_after == snapshot_before, "Filesystem state mutated despite preflight rejection"


# ==============================================================================
# GROUP B: Multi-case Later-Failure Atomicity
# ==============================================================================

@pytest.mark.parametrize(
    "defect_type, retry_until_complete, expected_exception, err_pattern",
    [
        ("later_case_incompatible_version", False, ValueError, r"(?i)pipeline[ _-]?version"),
        ("later_case_incompatible_version", True, ValueError, r"(?i)pipeline[ _-]?version"),
        ("later_case_incompatible_hashes", False, ValueError, r"(?i)prompt[ _-]?hashes"),
        ("later_case_incompatible_hashes", True, ValueError, r"(?i)prompt[ _-]?hashes"),
        ("later_case_incompatible_fingerprint", False, ValueError, r"(?i)config[ _-]?fingerprint|fingerprint"),
        ("later_case_incompatible_fingerprint", True, ValueError, r"(?i)config[ _-]?fingerprint|fingerprint"),
        ("later_case_missing_sidecar", False, DecisionAuditError, r"(?i)audit|sidecar"),
        ("later_case_missing_sidecar", True, DecisionAuditError, r"(?i)audit|sidecar"),
    ],
    ids=[
        "later_case_incompatible_version-stop_on_failure",
        "later_case_incompatible_version-retry_until_complete",
        "later_case_incompatible_hashes-stop_on_failure",
        "later_case_incompatible_hashes-retry_until_complete",
        "later_case_incompatible_fingerprint-stop_on_failure",
        "later_case_incompatible_fingerprint-retry_until_complete",
        "later_case_missing_sidecar-stop_on_failure",
        "later_case_missing_sidecar-retry_until_complete",
    ],
)
def test_phase7a_later_case_incompatibility_blocks_earlier_case(
    tmp_path: Path,
    defect_type: str,
    retry_until_complete: bool,
    expected_exception: type[Exception],
    err_pattern: str,
):
    """Prove a defect in Case 2 prevents Case 1 execution and leaves all state untouched across both engine modes.

    Case 1 is a new case (case directory does not exist).
    Case 2 is an existing case with one isolated defect.
    Asserts Case 1's directory is never created, Case 2 is not mutated, zero progress calls occur, and zero workers start.
    """
    base_out_dir = tmp_path / "base_out"
    base_out_dir.mkdir(parents=True, exist_ok=True)

    case1 = _create_valid_case(benchmark="locomo", case_id="conv-30", source_index=0)
    case2 = _create_valid_case(benchmark="locomo", case_id="conv-31", source_index=1)

    case1_dir = _get_adapter_case_dir(base_out_dir, case1)
    case2_dir = _get_adapter_case_dir(base_out_dir, case2)
    case2_dir.mkdir(parents=True, exist_ok=True)

    note_prefix = format_note_prefix(date(2026, 1, 1), 1)
    (case2_dir / f"{note_prefix}note.md").write_text("Case 2 existing note content", encoding="utf-8")

    if defect_type != "later_case_missing_sidecar":
        _write_valid_phase6_sidecar(
            case_dir=case2_dir,
            benchmark="locomo",
            case_id="conv-31",
            interaction_id="int-001",
            note_prefix=note_prefix,
        )

    m_dict = _build_valid_manifest_dict("locomo", "conv-31")

    if defect_type == "later_case_incompatible_version":
        m_dict["pipeline_version"] = "four_pass_v0"
    elif defect_type == "later_case_incompatible_hashes":
        m_dict["prompt_hashes"] = dict(m_dict["prompt_hashes"])
        m_dict["prompt_hashes"]["user"] = "bad_hash_12345"
    elif defect_type == "later_case_incompatible_fingerprint":
        m_dict["config_fingerprint"] = "bad_fingerprint_hash"

    _write_manifest_dict(case2_dir, m_dict)

    snapshot_before = _snapshot_dir_and_files(tmp_path)
    assert not case1_dir.exists(), "Precondition: Case 1 directory must not exist before preflight"

    dummy_llm = MagicMock()
    dummy_llm.model_name = "gpt-4o"
    output_spy = MagicMock(spec=IngestionOutput)

    with patch("src.evaluations.locomo_runtime.create_case_ingestion_pipeline") as mock_pipeline_factory, \
         patch("src.evaluations.locomo_runtime.FileTagGraphStore") as mock_store_factory, \
         patch("src.evaluations.locomo_runtime.run_cases_concurrently", side_effect=SentinelExecutionReachedError("Reached worker boundary")) as mock_concurrent, \
         patch("src.evaluations.locomo_runtime.run_cases_until_complete", side_effect=SentinelExecutionReachedError("Reached worker boundary")) as mock_until_complete, \
         patch("src.evaluations.ingestion.manifest.write_ingestion_manifest") as mock_manifest_write, \
         patch("src.evaluations.ingestion.decision_audit.write_decision_audit_atomic") as mock_audit_write, \
         patch("concurrent.futures.ThreadPoolExecutor.submit") as mock_executor_submit:

        with pytest.raises(expected_exception, match=err_pattern):
            _invoke_benchmark_runtime(
                benchmark_name="locomo",
                cases_to_run=[case1, case2],
                base_out_dir=base_out_dir,
                create_llm_for_worker=lambda _id: dummy_llm,
                provider="openai",
                workers=2,
                retry_failed_cases_until_complete=retry_until_complete,
                output=output_spy,
            )

        assert not case1_dir.exists(), "Case 1 directory must not be created when preflight fails on Case 2"
        mock_pipeline_factory.assert_not_called()
        mock_store_factory.assert_not_called()
        mock_concurrent.assert_not_called()
        mock_until_complete.assert_not_called()
        mock_manifest_write.assert_not_called()
        mock_audit_write.assert_not_called()
        mock_executor_submit.assert_not_called()
        assert output_spy.mock_calls == [], "Expected zero output/progress calls when later case fails preflight"

    snapshot_after = _snapshot_dir_and_files(tmp_path)
    assert snapshot_after == snapshot_before, "Filesystem state mutated despite multi-case preflight rejection"


def test_phase7a_positive_multi_case_selection_reaches_scheduler_after_preflight(tmp_path: Path):
    """Prove a valid multi-case selection (three benchmark-native LoCoMo cases) passes preflight and reaches scheduler."""
    base_out_dir = tmp_path / "base_out"
    base_out_dir.mkdir(parents=True, exist_ok=True)

    # Three benchmark-native LoCoMo cases representing:
    # 1. New case (no directory)
    # 2. Manifest-only case (existing directory with valid manifest, no notes)
    # 3. Committed-note case (existing directory with valid manifest, note, and matching sidecar)
    int1 = _create_valid_interaction(interaction_id="int-001")
    int2 = _create_valid_interaction(interaction_id="int-002")
    int3 = _create_valid_interaction(interaction_id="int-003")

    case1 = _create_valid_case(benchmark="locomo", case_id="conv-30", source_index=0, interactions=(int1,))
    case2 = _create_valid_case(benchmark="locomo", case_id="conv-31", source_index=1, interactions=(int2,))
    case3 = _create_valid_case(benchmark="locomo", case_id="conv-32", source_index=2, interactions=(int3,))

    case1_dir = _get_adapter_case_dir(base_out_dir, case1)
    case2_dir = _get_adapter_case_dir(base_out_dir, case2)
    case3_dir = _get_adapter_case_dir(base_out_dir, case3)

    assert len({case1_dir, case2_dir, case3_dir}) == 3, "Expected three distinct derived case directories"

    # Case 1: no directory created beforehand
    # Case 2: existing directory with valid manifest, no notes
    case2_dir.mkdir(parents=True, exist_ok=True)
    _write_valid_manifest(case2_dir, "locomo", "conv-31")

    # Case 3: existing directory with valid manifest, committed note, and matching sidecar
    case3_dir.mkdir(parents=True, exist_ok=True)
    _write_valid_manifest(case3_dir, "locomo", "conv-32")
    note_prefix = format_note_prefix(date(2026, 1, 1), 1)
    (case3_dir / f"{note_prefix}note.md").write_text("Case 3 committed note", encoding="utf-8")
    _write_valid_phase6_sidecar(case3_dir, "locomo", "conv-32", "int-003", note_prefix)

    dummy_llm = MagicMock()
    dummy_llm.model_name = "gpt-4o"

    with patch("src.evaluations.locomo_runtime.run_cases_concurrently", side_effect=SentinelExecutionReachedError("Reached scheduler boundary")) as mock_concurrent:
        with pytest.raises(SentinelExecutionReachedError, match="Reached scheduler boundary"):
            _invoke_benchmark_runtime(
                benchmark_name="locomo",
                cases_to_run=[case1, case2, case3],
                base_out_dir=base_out_dir,
                create_llm_for_worker=lambda _id: dummy_llm,
                provider="openai",
                workers=3,
            )
        assert mock_concurrent.call_count == 1, "Expected run_cases_concurrently to be invoked after preflight passes"


# ==============================================================================
# GROUP C: Committed-Sidecar Compatibility
# ==============================================================================

@pytest.mark.parametrize(
    "defect_type, expected_exception, err_pattern",
    [
        ("valid_matching_sidecar", SentinelExecutionReachedError, r"Reached scheduler boundary"),
        ("missing_sidecar", DecisionAuditError, r"(?i)audit|sidecar"),
        ("malformed_json_sidecar", DecisionAuditError, r"(?i)audit|sidecar|json"),
        ("malformed_schema_sidecar", DecisionAuditError, r"(?i)audit|sidecar|schema"),
        ("mismatched_benchmark_sidecar", DecisionAuditError, r"(?i)benchmark"),
        ("mismatched_case_id_sidecar", DecisionAuditError, r"(?i)case[ _-]?id"),
        ("mismatched_interaction_id_sidecar", DecisionAuditError, r"(?i)interaction[ _-]?id"),
        ("mismatched_note_prefix_sidecar", DecisionAuditError, r"(?i)note[ _-]?prefix"),
        ("mismatched_pipeline_version_sidecar", DecisionAuditError, r"(?i)pipeline[ _-]?version"),
        ("multiple_matching_notes_for_same_prefix", RuntimeError, r"(?i)multiple notes|prefix"),
    ],
    ids=[
        "valid_matching_sidecar",
        "missing_sidecar",
        "malformed_json_sidecar",
        "malformed_schema_sidecar",
        "mismatched_benchmark_sidecar",
        "mismatched_case_id_sidecar",
        "mismatched_interaction_id_sidecar",
        "mismatched_note_prefix_sidecar",
        "mismatched_pipeline_version_sidecar",
        "multiple_matching_notes_for_same_prefix",
    ],
)
def test_phase7a_resume_preflight_validates_required_sidecars(
    tmp_path: Path,
    defect_type: str,
    expected_exception: type[Exception],
    err_pattern: str,
):
    """Prove committed interaction sidecars are validated during preflight before worker execution.

    For valid_matching_sidecar: reaches SentinelExecutionReachedError.
    For invalid sidecar defects: fails closed with expected exception and leaves filesystem untouched.
    Requires exact RuntimeError for multiple notes (matching Phase 6 contract).
    Asserts zero calls to both run_cases_concurrently and run_cases_until_complete on failure.
    """
    base_out_dir = tmp_path / "base_out"
    base_out_dir.mkdir(parents=True, exist_ok=True)

    case_obj = _create_valid_case(benchmark="locomo", case_id="conv-30")
    case_dir = _get_adapter_case_dir(base_out_dir, case_obj)
    case_dir.mkdir(parents=True, exist_ok=True)

    _write_valid_manifest(case_dir, "locomo", "conv-30")

    note_prefix = format_note_prefix(date(2026, 1, 1), 1)
    (case_dir / f"{note_prefix}note.md").write_text("Committed note content", encoding="utf-8")

    if defect_type == "multiple_matching_notes_for_same_prefix":
        (case_dir / f"{note_prefix}note_dup.md").write_text("Duplicate note for same prefix", encoding="utf-8")

    if defect_type == "valid_matching_sidecar" or defect_type == "multiple_matching_notes_for_same_prefix":
        _write_valid_phase6_sidecar(case_dir, "locomo", "conv-30", "int-001", note_prefix)
    elif defect_type == "missing_sidecar":
        pass  # Sidecar intentionally missing
    elif defect_type == "malformed_json_sidecar":
        _write_raw_sidecar_bytes(case_dir, "int-001", "{invalid json content")
    else:
        audit_dict = _create_valid_phase6_sidecar_dict(benchmark="locomo", case_id="conv-30", interaction_id="int-001", note_prefix=note_prefix)
        if defect_type == "malformed_schema_sidecar":
            audit_dict.pop("stage_status", None)
        elif defect_type == "mismatched_benchmark_sidecar":
            audit_dict["benchmark"] = "atant"
        elif defect_type == "mismatched_case_id_sidecar":
            audit_dict["case_id"] = "conv-999"
        elif defect_type == "mismatched_interaction_id_sidecar":
            audit_dict["interaction_id"] = "int-999"
        elif defect_type == "mismatched_note_prefix_sidecar":
            audit_dict["note_prefix"] = "2026-01-01-999-"
        elif defect_type == "mismatched_pipeline_version_sidecar":
            audit_dict["pipeline_version"] = "four_pass_v0"

        _write_raw_sidecar_bytes(case_dir, "int-001", json.dumps(audit_dict))

    snapshot_before = _snapshot_dir_and_files(tmp_path)

    dummy_llm = MagicMock()
    dummy_llm.model_name = "gpt-4o"
    output_spy = MagicMock(spec=IngestionOutput)

    with patch("src.evaluations.locomo_runtime.create_case_ingestion_pipeline") as mock_pipeline_factory, \
         patch("src.evaluations.locomo_runtime.FileTagGraphStore") as mock_store_factory, \
         patch("src.evaluations.locomo_runtime.run_cases_concurrently", side_effect=SentinelExecutionReachedError("Reached scheduler boundary")) as mock_concurrent, \
         patch("src.evaluations.locomo_runtime.run_cases_until_complete", side_effect=SentinelExecutionReachedError("Reached scheduler boundary")) as mock_until_complete, \
         patch("src.evaluations.ingestion.manifest.write_ingestion_manifest") as mock_manifest_write, \
         patch("src.evaluations.ingestion.decision_audit.write_decision_audit_atomic") as mock_audit_write, \
         patch("concurrent.futures.ThreadPoolExecutor.submit") as mock_executor_submit:

        with pytest.raises(expected_exception, match=err_pattern):
            _invoke_benchmark_runtime(
                benchmark_name="locomo",
                cases_to_run=[case_obj],
                base_out_dir=base_out_dir,
                create_llm_for_worker=lambda _id: dummy_llm,
                provider="openai",
                workers=1,
                output=output_spy,
            )

        if defect_type == "valid_matching_sidecar":
            assert mock_concurrent.call_count == 1
        else:
            mock_pipeline_factory.assert_not_called()
            mock_store_factory.assert_not_called()
            mock_concurrent.assert_not_called()
            mock_until_complete.assert_not_called()
            mock_manifest_write.assert_not_called()
            mock_audit_write.assert_not_called()
            mock_executor_submit.assert_not_called()
            assert output_spy.mock_calls == [], "Expected zero output calls for invalid sidecar selection"

            snapshot_after = _snapshot_dir_and_files(tmp_path)
            assert snapshot_after == snapshot_before, "Filesystem state mutated despite sidecar preflight rejection"


def test_phase7a_uncommitted_interaction_does_not_require_sidecar(tmp_path: Path):
    """Prove an interaction without a committed note does not require a sidecar and passes preflight."""
    base_out_dir = tmp_path / "base_out"
    base_out_dir.mkdir(parents=True, exist_ok=True)

    int1 = _create_valid_interaction(interaction_id="int-001", note_ordinal=1)
    int2 = _create_valid_interaction(interaction_id="int-002", note_ordinal=2)
    case_obj = _create_valid_case(benchmark="locomo", case_id="conv-30", interactions=(int1, int2))

    case_dir = _get_adapter_case_dir(base_out_dir, case_obj)
    case_dir.mkdir(parents=True, exist_ok=True)
    _write_valid_manifest(case_dir, "locomo", "conv-30")

    # Only int1 has a committed note and sidecar. int2 has NO committed note or sidecar.
    note1_prefix = format_note_prefix(date(2026, 1, 1), 1)
    (case_dir / f"{note1_prefix}note.md").write_text("Committed note 1 content", encoding="utf-8")
    _write_valid_phase6_sidecar(case_dir, "locomo", "conv-30", "int-001", note1_prefix)

    dummy_llm = MagicMock()
    dummy_llm.model_name = "gpt-4o"

    with patch("src.evaluations.locomo_runtime.run_cases_concurrently", side_effect=SentinelExecutionReachedError("Reached scheduler boundary")) as mock_concurrent:
        with pytest.raises(SentinelExecutionReachedError, match="Reached scheduler boundary"):
            _invoke_benchmark_runtime(
                benchmark_name="locomo",
                cases_to_run=[case_obj],
                base_out_dir=base_out_dir,
                create_llm_for_worker=lambda _id: dummy_llm,
                provider="openai",
                workers=1,
            )
        assert mock_concurrent.call_count == 1, "Uncommitted interaction without sidecar should pass preflight"


def test_phase7a_orphan_sidecar_without_note_retains_phase6_behavior(tmp_path: Path):
    """Prove a malformed/identity-mismatched orphan sidecar without a note does not trigger Phase 7A-3 preflight failure.

    Uses a malformed JSON orphan sidecar for int-001 when NO committed note exists for int-001.
    Proves Phase 7A-3 preflight ignores it and reaches scheduler; Phase 6 remains responsible during turn execution.
    """
    base_out_dir = tmp_path / "base_out"
    base_out_dir.mkdir(parents=True, exist_ok=True)

    int1 = _create_valid_interaction(interaction_id="int-001", note_ordinal=1)
    case_obj = _create_valid_case(benchmark="locomo", case_id="conv-30", interactions=(int1,))

    case_dir = _get_adapter_case_dir(base_out_dir, case_obj)
    case_dir.mkdir(parents=True, exist_ok=True)
    _write_valid_manifest(case_dir, "locomo", "conv-30")

    # Write a MALFORMED JSON orphan sidecar for int-001, but DO NOT write note file
    _write_raw_sidecar_bytes(case_dir, "int-001", "{malformed_orphan_sidecar_json")

    dummy_llm = MagicMock()
    dummy_llm.model_name = "gpt-4o"

    with patch("src.evaluations.locomo_runtime.run_cases_concurrently", side_effect=SentinelExecutionReachedError("Reached scheduler boundary")) as mock_concurrent:
        with pytest.raises(SentinelExecutionReachedError, match="Reached scheduler boundary"):
            _invoke_benchmark_runtime(
                benchmark_name="locomo",
                cases_to_run=[case_obj],
                base_out_dir=base_out_dir,
                create_llm_for_worker=lambda _id: dummy_llm,
                provider="openai",
                workers=1,
            )
        assert mock_concurrent.call_count == 1, "Orphan sidecar without committed note should not block preflight"


# ==============================================================================
# GROUP D: Positive Preflight Boundaries & Directory Semantics
# ==============================================================================

def test_phase7a_positive_preflight_new_case(tmp_path: Path):
    """Prove a completely new case (no case directory) passes preflight and reaches scheduler boundary."""
    base_out_dir = tmp_path / "base_out"
    base_out_dir.mkdir(parents=True, exist_ok=True)

    case_obj = _create_valid_case(benchmark="locomo", case_id="conv-30")
    case_dir = _get_adapter_case_dir(base_out_dir, case_obj)
    assert not case_dir.exists(), "Precondition: case directory must not exist"

    dummy_llm = MagicMock()
    dummy_llm.model_name = "gpt-4o"

    with patch("src.evaluations.locomo_runtime.run_cases_concurrently", side_effect=SentinelExecutionReachedError("Reached scheduler boundary")) as mock_concurrent:
        with pytest.raises(SentinelExecutionReachedError, match="Reached scheduler boundary"):
            _invoke_benchmark_runtime(
                benchmark_name="locomo",
                cases_to_run=[case_obj],
                base_out_dir=base_out_dir,
                create_llm_for_worker=lambda _id: dummy_llm,
                provider="openai",
                workers=1,
            )
        assert mock_concurrent.call_count == 1


def test_phase7a_positive_preflight_existing_manifest_no_notes(tmp_path: Path):
    """Prove an existing case directory with a valid manifest but no notes passes preflight and reaches scheduler boundary."""
    base_out_dir = tmp_path / "base_out"
    base_out_dir.mkdir(parents=True, exist_ok=True)

    case_obj = _create_valid_case(benchmark="locomo", case_id="conv-30")
    case_dir = _get_adapter_case_dir(base_out_dir, case_obj)
    case_dir.mkdir(parents=True, exist_ok=True)
    _write_valid_manifest(case_dir, "locomo", "conv-30")

    dummy_llm = MagicMock()
    dummy_llm.model_name = "gpt-4o"

    with patch("src.evaluations.locomo_runtime.run_cases_concurrently", side_effect=SentinelExecutionReachedError("Reached scheduler boundary")) as mock_concurrent:
        with pytest.raises(SentinelExecutionReachedError, match="Reached scheduler boundary"):
            _invoke_benchmark_runtime(
                benchmark_name="locomo",
                cases_to_run=[case_obj],
                base_out_dir=base_out_dir,
                create_llm_for_worker=lambda _id: dummy_llm,
                provider="openai",
                workers=1,
            )
        assert mock_concurrent.call_count == 1


def test_phase7a_positive_preflight_existing_note_exact_manifest_and_sidecar(tmp_path: Path):
    """Prove an existing case with exact manifest, committed note, and matching sidecar passes preflight and reaches scheduler boundary."""
    base_out_dir = tmp_path / "base_out"
    base_out_dir.mkdir(parents=True, exist_ok=True)

    case_obj = _create_valid_case(benchmark="locomo", case_id="conv-30")
    case_dir = _get_adapter_case_dir(base_out_dir, case_obj)
    case_dir.mkdir(parents=True, exist_ok=True)
    _write_valid_manifest(case_dir, "locomo", "conv-30")

    note_prefix = format_note_prefix(date(2026, 1, 1), 1)
    (case_dir / f"{note_prefix}note.md").write_text("Committed note content", encoding="utf-8")
    _write_valid_phase6_sidecar(case_dir, "locomo", "conv-30", "int-001", note_prefix)

    dummy_llm = MagicMock()
    dummy_llm.model_name = "gpt-4o"

    with patch("src.evaluations.locomo_runtime.run_cases_concurrently", side_effect=SentinelExecutionReachedError("Reached scheduler boundary")) as mock_concurrent:
        with pytest.raises(SentinelExecutionReachedError, match="Reached scheduler boundary"):
            _invoke_benchmark_runtime(
                benchmark_name="locomo",
                cases_to_run=[case_obj],
                base_out_dir=base_out_dir,
                create_llm_for_worker=lambda _id: dummy_llm,
                provider="openai",
                workers=1,
            )
        assert mock_concurrent.call_count == 1


def test_phase7a_positive_preflight_existing_directory_no_manifest(tmp_path: Path):
    """Prove an existing empty case directory with no manifest and no notes is treated as new/empty state and reaches scheduler."""
    base_out_dir = tmp_path / "base_out"
    base_out_dir.mkdir(parents=True, exist_ok=True)

    case_obj = _create_valid_case(benchmark="locomo", case_id="conv-30")
    case_dir = _get_adapter_case_dir(base_out_dir, case_obj)
    case_dir.mkdir(parents=True, exist_ok=True)

    dummy_llm = MagicMock()
    dummy_llm.model_name = "gpt-4o"

    with patch("src.evaluations.locomo_runtime.run_cases_concurrently", side_effect=SentinelExecutionReachedError("Reached scheduler boundary")) as mock_concurrent:
        with pytest.raises(SentinelExecutionReachedError, match="Reached scheduler boundary"):
            _invoke_benchmark_runtime(
                benchmark_name="locomo",
                cases_to_run=[case_obj],
                base_out_dir=base_out_dir,
                create_llm_for_worker=lambda _id: dummy_llm,
                provider="openai",
                workers=1,
            )
        assert mock_concurrent.call_count == 1


def test_phase7a_positive_preflight_existing_directory_ontology_only(tmp_path: Path):
    """Prove an existing case directory containing ONLY ontology.md (no manifest, no notes) is treated as having no committed interaction notes and reaches scheduler."""
    base_out_dir = tmp_path / "base_out"
    base_out_dir.mkdir(parents=True, exist_ok=True)

    case_obj = _create_valid_case(benchmark="locomo", case_id="conv-30")
    case_dir = _get_adapter_case_dir(base_out_dir, case_obj)
    case_dir.mkdir(parents=True, exist_ok=True)
    (case_dir / "ontology.md").write_text("# Category Ontology\n* people/gina", encoding="utf-8")

    dummy_llm = MagicMock()
    dummy_llm.model_name = "gpt-4o"

    with patch("src.evaluations.locomo_runtime.run_cases_concurrently", side_effect=SentinelExecutionReachedError("Reached scheduler boundary")) as mock_concurrent:
        with pytest.raises(SentinelExecutionReachedError, match="Reached scheduler boundary"):
            _invoke_benchmark_runtime(
                benchmark_name="locomo",
                cases_to_run=[case_obj],
                base_out_dir=base_out_dir,
                create_llm_for_worker=lambda _id: dummy_llm,
                provider="openai",
                workers=1,
            )
        assert mock_concurrent.call_count == 1


@pytest.mark.parametrize(
    "benchmark_name",
    ["longmemeval", "atant", "locomo"],
)
def test_phase7a_builtin_specs_forward_model(benchmark_name: str, tmp_path: Path):
    """Prove built-in ingestion specs forward context.model to the benchmark runtime entrypoint."""
    from src.evaluations.cli_contracts import CacheMode, CaseSelection
    from src.evaluations.ingestion.builtin_specs import (
        _run_atant_four_pass,
        _run_locomo,
        _run_longmemeval,
    )
    from src.evaluations.ingestion.specs import IngestionRuntimeContext

    context = IngestionRuntimeContext(
        dataset_path=tmp_path / "dataset.json",
        output_root=tmp_path,
        selection=CaseSelection(),
        provider="openai",
        model="gpt-4o",
        workers=1,
        workers_per_key=1,
        total_workers=1,
        authentication_slot_count=1,
        cache_mode=CacheMode.DEFAULT,
        provider_attempts=3,
        validation_attempts=3,
        case_attempts=3,
        runtime_options={
            "model_context_limit": 65536,
            "model_output_limit": 32768,
        },
        load_selected_cases=lambda: [],
        create_llm_for_worker=MagicMock(),
        output=MagicMock(spec=IngestionOutput),
    )

    dispatch_fn = {
        "longmemeval": _run_longmemeval,
        "atant": _run_atant_four_pass,
        "locomo": _run_locomo,
    }[benchmark_name]

    target_patch_name = {
        "longmemeval": "src.evaluations.ingestion.builtin_specs.run_longmemeval_ingestion",
        "atant": "src.evaluations.ingestion.builtin_specs.run_atant_four_pass_ingestion",
        "locomo": "src.evaluations.ingestion.builtin_specs.run_locomo_ingestion",
    }[benchmark_name]

    with patch(target_patch_name) as mock_runtime:
        dispatch_fn(context)
        mock_runtime.assert_called_once()
        _, kwargs = mock_runtime.call_args
        assert kwargs.get("model") == "gpt-4o", (
            f"Built-in spec for {benchmark_name} did not pass model='gpt-4o' to runtime entrypoint, got {kwargs.get('model')!r}"
        )


@pytest.mark.parametrize("benchmark_name", ["locomo", "atant", "longmemeval"])
def test_phase7a_preflight_never_calls_create_llm_for_worker(tmp_path: Path, benchmark_name: str):
    """Prove preflight validation never invokes create_llm_for_worker for valid or invalid manifests."""
    base_out_dir = tmp_path / "base_out"
    base_out_dir.mkdir(parents=True, exist_ok=True)

    case_id = "1" if benchmark_name == "atant" else ("conv-30" if benchmark_name == "locomo" else "case_01")
    case_obj = _create_valid_case(benchmark=benchmark_name, case_id=case_id)
    case_dir = _get_adapter_case_dir(base_out_dir, case_obj)
    case_dir.mkdir(parents=True, exist_ok=True)

    note_prefix = format_note_prefix(date(2026, 1, 1), 1)
    (case_dir / f"{note_prefix}note.md").write_text("Existing note content", encoding="utf-8")
    _write_valid_phase6_sidecar(case_dir, benchmark_name, case_id, "int-001", note_prefix)

    m_dict = _build_valid_manifest_dict(benchmark_name, case_id)
    _write_manifest_dict(case_dir, m_dict)

    llm_factory_spy = MagicMock(side_effect=RuntimeError("create_llm_for_worker MUST NOT be called during preflight!"))

    runtime_module_name = f"src.evaluations.{benchmark_name}_runtime"
    if benchmark_name == "atant":
        runtime_module_name = "src.evaluations.atant_runtime"

    with patch(f"{runtime_module_name}.run_cases_concurrently", side_effect=SentinelExecutionReachedError("Reached worker boundary")):
        try:
            _invoke_benchmark_runtime(
                benchmark_name=benchmark_name,
                cases_to_run=[case_obj],
                base_out_dir=base_out_dir,
                create_llm_for_worker=llm_factory_spy,
                provider="openai",
                model="gpt-4o",
            )
        except SentinelExecutionReachedError:
            pass

    assert llm_factory_spy.call_count == 0, (
        f"create_llm_for_worker was called {llm_factory_spy.call_count} time(s) during preflight for {benchmark_name}"
    )


@pytest.mark.parametrize("benchmark_name", ["locomo", "atant", "longmemeval"])
def test_phase7a_mismatched_manifest_model_fails_before_client_creation_or_mutation(
    tmp_path: Path, benchmark_name: str
):
    """Prove an existing manifest with mismatching model fails before client creation or mutation."""
    base_out_dir = tmp_path / "base_out"
    base_out_dir.mkdir(parents=True, exist_ok=True)

    case_id = "1" if benchmark_name == "atant" else ("conv-30" if benchmark_name == "locomo" else "case_01")
    case_obj = _create_valid_case(benchmark=benchmark_name, case_id=case_id)
    case_dir = _get_adapter_case_dir(base_out_dir, case_obj)
    case_dir.mkdir(parents=True, exist_ok=True)

    note_prefix = format_note_prefix(date(2026, 1, 1), 1)
    (case_dir / f"{note_prefix}note.md").write_text("Existing note content", encoding="utf-8")
    _write_valid_phase6_sidecar(case_dir, benchmark_name, case_id, "int-001", note_prefix)

    # Write manifest with model "claude-3-5-sonnet"
    m_dict = _build_valid_manifest_dict(benchmark_name, case_id)
    m_dict["model"] = "claude-3-5-sonnet"
    _write_manifest_dict(case_dir, m_dict)

    snapshot_before = _snapshot_dir_and_files(tmp_path)
    llm_factory_spy = MagicMock(side_effect=RuntimeError("Client creation prohibited"))

    runtime_module_name = f"src.evaluations.{benchmark_name}_runtime"
    if benchmark_name == "atant":
        runtime_module_name = "src.evaluations.atant_runtime"

    with patch(f"{runtime_module_name}.run_cases_concurrently", side_effect=SentinelExecutionReachedError("Reached worker boundary")):
        with pytest.raises(ValueError, match=r"(?i)model"):
            _invoke_benchmark_runtime(
                benchmark_name=benchmark_name,
                cases_to_run=[case_obj],
                base_out_dir=base_out_dir,
                create_llm_for_worker=llm_factory_spy,
                provider="openai",
                model="gpt-4o",
            )

    snapshot_after = _snapshot_dir_and_files(tmp_path)
    assert snapshot_before == snapshot_after, "Filesystem was mutated during rejected model preflight"
    assert llm_factory_spy.call_count == 0, "LLM client was created during rejected model preflight"


@pytest.mark.parametrize("benchmark_name", ["locomo", "atant", "longmemeval"])
def test_phase7a_omitted_model_parameter_fails_before_client_creation_or_mutation(
    tmp_path: Path, benchmark_name: str
):
    """Prove that omitting the required model parameter from runtime entrypoint fails before client creation or mutation."""
    base_out_dir = tmp_path / "base_out"
    base_out_dir.mkdir(parents=True, exist_ok=True)

    case_id = "1" if benchmark_name == "atant" else ("conv-30" if benchmark_name == "locomo" else "case_01")
    case_obj = _create_valid_case(benchmark=benchmark_name, case_id=case_id)
    case_dir = _get_adapter_case_dir(base_out_dir, case_obj)
    case_dir.mkdir(parents=True, exist_ok=True)

    snapshot_before = _snapshot_dir_and_files(tmp_path)
    llm_factory_spy = MagicMock(side_effect=RuntimeError("Client creation prohibited"))

    fn = {
        "locomo": run_locomo_ingestion,
        "atant": run_atant_four_pass_ingestion,
        "longmemeval": run_longmemeval_ingestion,
    }[benchmark_name]

    runtime_module_name = f"src.evaluations.{benchmark_name}_runtime"
    if benchmark_name == "atant":
        runtime_module_name = "src.evaluations.atant_runtime"

    with patch(f"{runtime_module_name}.run_cases_concurrently", side_effect=SentinelExecutionReachedError("Reached worker boundary")):
        with pytest.raises((TypeError, ValueError), match=r"(?i)model|required"):
            kwargs = {
                "cases_to_run": [case_obj],
                "base_out_dir": base_out_dir,
                "create_llm_for_worker": llm_factory_spy,
                "provider": "openai",
                # Intentionally OMIT model parameter
                "workers": 1,
                "model_context_limit": 65536,
                "model_output_limit": 32768,
            }
            if benchmark_name == "locomo":
                kwargs["rendering_mode"] = "speaker_caption"
            fn(**kwargs)

    snapshot_after = _snapshot_dir_and_files(tmp_path)
    assert snapshot_before == snapshot_after, "Filesystem was mutated when model parameter was omitted"
    assert llm_factory_spy.call_count == 0, "LLM client was created when model parameter was omitted"


def test_phase7a_sidecar_preflight_resolves_none_note_ordinal(tmp_path: Path):
    """Prove sidecar preflight resolves multiple note_ordinal=None interactions canonically using per-case date counters."""
    base_out_dir = tmp_path / "base_out"
    base_out_dir.mkdir(parents=True, exist_ok=True)

    # 3 interactions with note_ordinal=None across two dates
    inter1 = BenchmarkInteraction(
        interaction_id="int-001",
        source_id="src-001",
        user_text="Hello 1",
        assistant_text="Hi 1",
        occurred_at=datetime(2026, 1, 1, 0, 0, 0),
        note_date=date(2026, 1, 1),
        note_ordinal=None,
    )
    inter2 = BenchmarkInteraction(
        interaction_id="int-002",
        source_id="src-002",
        user_text="Hello 2",
        assistant_text="Hi 2",
        occurred_at=datetime(2026, 1, 1, 0, 0, 0),
        note_date=date(2026, 1, 1),
        note_ordinal=None,
    )
    inter3 = BenchmarkInteraction(
        interaction_id="int-003",
        source_id="src-003",
        user_text="Hello 3",
        assistant_text="Hi 3",
        occurred_at=datetime(2026, 1, 2, 0, 0, 0),
        note_date=date(2026, 1, 2),
        note_ordinal=None,
    )
    case_obj = BenchmarkCase(
        benchmark="locomo",
        case_id="conv-none-ord",
        display_name="Case None Ord",
        interactions=(inter1, inter2, inter3),
    )
    case_dir = _get_adapter_case_dir(base_out_dir, case_obj)
    case_dir.mkdir(parents=True, exist_ok=True)

    # Expected canonical prefixes:
    # 2026-01-01 -> 001, 002
    # 2026-01-02 -> 001 (resets for new date)
    prefix1 = "2026-01-01-001-"
    prefix2 = "2026-01-01-002-"
    prefix3 = "2026-01-02-001-"

    for prefix in [prefix1, prefix2, prefix3]:
        (case_dir / f"{prefix}note.md").write_text(f"Note for {prefix}", encoding="utf-8")

    _write_valid_phase6_sidecar(case_dir, "locomo", "conv-none-ord", "int-001", prefix1)
    _write_valid_phase6_sidecar(case_dir, "locomo", "conv-none-ord", "int-002", prefix2)
    _write_valid_phase6_sidecar(case_dir, "locomo", "conv-none-ord", "int-003", prefix3)

    m_dict = _build_valid_manifest_dict("locomo", "conv-none-ord")
    _write_manifest_dict(case_dir, m_dict)

    dummy_llm = MagicMock()
    dummy_llm.model_name = "gpt-4o"

    with patch("src.evaluations.locomo_runtime.run_cases_concurrently", side_effect=SentinelExecutionReachedError("Reached scheduler boundary")):
        with pytest.raises(SentinelExecutionReachedError):
            _invoke_benchmark_runtime(
                benchmark_name="locomo",
                cases_to_run=[case_obj],
                base_out_dir=base_out_dir,
                create_llm_for_worker=lambda _id: dummy_llm,
                provider="openai",
                model="gpt-4o",
            )


def test_phase7a_directory_impostor_md_is_not_treated_as_committed_note(tmp_path: Path):
    """Prove a directory named like *.md is not treated as a committed interaction note."""
    base_out_dir = tmp_path / "base_out"
    base_out_dir.mkdir(parents=True, exist_ok=True)

    case_obj = _create_valid_case(benchmark="locomo", case_id="conv-impostor")
    case_dir = _get_adapter_case_dir(base_out_dir, case_obj)
    case_dir.mkdir(parents=True, exist_ok=True)

    # Create a DIRECTORY (impostor) named 2026-01-01-001-impostor.md
    impostor_dir = case_dir / "2026-01-01-001-impostor.md"
    impostor_dir.mkdir(parents=True, exist_ok=True)

    dummy_llm = MagicMock()
    dummy_llm.model_name = "gpt-4o"

    with patch("src.evaluations.locomo_runtime.run_cases_concurrently", side_effect=SentinelExecutionReachedError("Reached scheduler boundary")):
        with pytest.raises(SentinelExecutionReachedError):
            _invoke_benchmark_runtime(
                benchmark_name="locomo",
                cases_to_run=[case_obj],
                base_out_dir=base_out_dir,
                create_llm_for_worker=lambda _id: dummy_llm,
                provider="openai",
                model="gpt-4o",
            )
