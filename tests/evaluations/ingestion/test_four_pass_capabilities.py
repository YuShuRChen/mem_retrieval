"""Phase 7A-2 behavior tests for CLI capabilities, propagation, and fingerprint identity.

Row 1: CLI and runtime-options capability boundary.
Row 2: End-to-end capability propagation across dispatch, factories, pipeline, and pruning.
Row 3: Configuration-fingerprint identity and exclusion contracts.
"""

import ast
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from src.evaluations.benchmarking.contracts import BenchmarkCase
from src.evaluations.benchmarking.runtime_contracts import CaseRunSummary
from src.evaluations.cli_contracts import CacheMode, CaseSelection, IngestionOptions
from src.evaluations.ingest_benchmark import main, parse_ingestion_args, run_ingestion
from src.evaluations.ingestion.concurrent_runtime import ConcurrentRunOutcome
from src.evaluations.ingestion.manifest import (
    IngestionManifest,
    compute_config_fingerprint,
    extraction_prompt_hashes,
    validate_manifest_for_resume,
)
from src.evaluations.ingestion.output import IngestionOutput
from src.evaluations.ingestion.pipeline_factory import create_case_ingestion_pipeline
from src.evaluations.ingestion.specs import IngestionRuntimeContext
from src.methods.tag_graph.ingestion.contracts import TurnInput
from src.methods.tag_graph.ingestion.group_resolution import (
    GroupResolutionResult,
    resolve_tag_groups,
)
from src.methods.tag_graph.ingestion.pipeline import FourPassIngestionPipeline
from src.methods.tag_graph.ingestion.pruning import (
    PruningStageResult,
    prune_mappings,
)
from src.methods.tag_graph.ingestion.tag_grouping import (
    build_tag_resolution_groups,
    compute_group_key,
    verify_group_key,
)


# ==============================================================================
# Row 1: CLI and Runtime Options Capability Boundary
# ==============================================================================


def test_phase7a2_ingestion_options_dataclass_shape():
    """Public shape test requiring model_context_limit and model_output_limit dataclass fields in IngestionOptions.

    Baseline expected: Fails red in Subphase A with AssertionError because fields do not exist on IngestionOptions dataclass yet.
    """
    fields = IngestionOptions.__dataclass_fields__
    assert "model_context_limit" in fields, "IngestionOptions must define model_context_limit dataclass field"
    assert "model_output_limit" in fields, "IngestionOptions must define model_output_limit dataclass field"


def test_phase7a2_cli_capability_parser_defaults(tmp_path: Path):
    """Prove CLI parser defaults model_context_limit and model_output_limit to None.

    Directly accesses args.model_context_limit and args.model_output_limit without getattr fallback.
    Baseline expected: Fails red in Subphase A with AttributeError because parser arguments do not exist on args Namespace yet.
    """
    dataset_file = str(tmp_path / "dataset.json")
    output_dir = str(tmp_path / "out")

    args = parse_ingestion_args([
        "--benchmark", "atant",
        "--dataset", dataset_file,
        "--output-root", output_dir,
        "--provider", "openai",
    ])

    assert args.model_context_limit is None
    assert args.model_output_limit is None


def test_phase7a2_cli_capability_parser_explicit_integers(tmp_path: Path):
    """Prove CLI parser parses explicit positive integers into args directly.

    Baseline expected: Fails red in Subphase A with SystemExit(2) because --model-context-limit is an unrecognized CLI argument.
    """
    dataset_file = tmp_path / "dataset.json"
    dataset_file.write_text("[]", encoding="utf-8")
    output_dir = tmp_path / "out"

    args = parse_ingestion_args([
        "--benchmark", "atant",
        "--dataset", str(dataset_file),
        "--output-root", str(output_dir),
        "--provider", "openai",
        "--model-context-limit", "123456",
        "--model-output-limit", "65432",
    ])

    assert args.model_context_limit == 123456
    assert args.model_output_limit == 65432


def test_phase7a2_cli_main_to_ingestion_options_propagation(tmp_path: Path):
    """Prove main() CLI entry point parses flags into IngestionOptions with exact capability values.

    Baseline expected: Fails red in Subphase A with SystemExit(2) during CLI argument parsing.
    """
    dataset_file = tmp_path / "dataset.json"
    dataset_file.write_text("[]", encoding="utf-8")
    out_root = tmp_path / "out"

    with patch("src.evaluations.ingest_benchmark.TerminalIngestionOutput"), \
         patch("src.evaluations.ingest_benchmark.run_ingestion") as mock_run_ingestion:
        main([
            "--benchmark", "atant",
            "--dataset", str(dataset_file),
            "--output-root", str(out_root),
            "--provider", "openai",
            "--model", "gpt-4o",
            "--api-key", "test_key_123",
            "--model-context-limit", "123456",
            "--model-output-limit", "65432",
        ])

        mock_run_ingestion.assert_called_once()
        parsed_options = mock_run_ingestion.call_args[0][0]
        assert parsed_options.model_context_limit == 123456
        assert parsed_options.model_output_limit == 65432


def test_phase7a2_four_pass_mode_forwards_capabilities_to_runtime_options(tmp_path: Path):
    """Prove run_ingestion forwards capability limits from IngestionOptions into runtime_options["model_context_limit"] and ["model_output_limit"].

    Baseline expected: Fails red in Subphase A with TypeError because IngestionOptions does not take capability kwargs yet.
    """
    dataset_file = tmp_path / "dataset.json"
    dataset_file.write_text("[]", encoding="utf-8")
    out_root = tmp_path / "out"

    selection = CaseSelection(split="test")
    options = IngestionOptions(
        benchmark="atant",
        dataset_path=dataset_file,
        output_root=out_root,
        split="test",
        selection=selection,
        provider="openai",
        model="gpt-4o",
        ingestion_mode="four-pass",
        cache_mode=CacheMode.DISABLED,
        provider_attempts=3,
        validation_attempts=3,
        case_attempts=3,
        workers=1,
        model_context_limit=123456,
        model_output_limit=65432,
    )

    with patch("src.evaluations.ingest_benchmark.ingest_benchmark") as mock_ingest:
        mock_ingest.return_value = MagicMock()
        run_ingestion(options, {})

        mock_ingest.assert_called_once()
        forwarded_runtime_options = mock_ingest.call_args.kwargs["runtime_options"]
        assert forwarded_runtime_options.get("model_context_limit") == 123456
        assert forwarded_runtime_options.get("model_output_limit") == 65432


@pytest.mark.parametrize(
    "context_val, output_val, exc_type, expected_field",
    [
        (None, 32768, ValueError, "model_context_limit"),
        (65536, None, ValueError, "model_output_limit"),
        (None, None, ValueError, "model_context_limit"),
        (True, 32768, TypeError, "model_context_limit"),
        (65536, False, TypeError, "model_output_limit"),
        (0, 32768, ValueError, "model_context_limit"),
        (65536, 0, ValueError, "model_output_limit"),
        (-1, 32768, ValueError, "model_context_limit"),
        (65536, -1, ValueError, "model_output_limit"),
        ("65536", 32768, TypeError, "model_context_limit"),
        (65536, "32768", TypeError, "model_output_limit"),
        (65536.0, 32768, TypeError, "model_context_limit"),
        (65536, 32768.0, TypeError, "model_output_limit"),
    ],
    ids=[
        "omitted_context",
        "omitted_output",
        "both_omitted",
        "bool_context",
        "bool_output",
        "zero_context",
        "zero_output",
        "negative_context",
        "negative_output",
        "str_context",
        "str_output",
        "float_context",
        "float_output",
    ],
)
def test_phase7a2_four_pass_mode_rejects_invalid_capabilities(
    tmp_path: Path,
    context_val: Any,
    output_val: Any,
    exc_type: type[Exception],
    expected_field: str,
):
    """Prove run_ingestion rejects omitted or invalid capability limits before adapter lookup, runtime dispatch, output events, or filesystem mutation.

    Requires captured exception NOT to contain 'unexpected keyword argument', preventing unknown keyword false greens.
    Baseline expected: Fails red in Subphase A with AssertionError because exception IS an unexpected keyword argument TypeError during IngestionOptions init.
    """
    dataset_file = tmp_path / "dataset.json"
    dataset_file.write_text("[]", encoding="utf-8")
    out_root = tmp_path / "out"
    selection = CaseSelection(split="test")

    snapshot_before = {p: (p.read_bytes() if p.is_file() else "dir") for p in tmp_path.glob("**/*")}
    output_spy = MagicMock(spec=IngestionOutput)

    with patch("src.evaluations.ingest_benchmark.get_builtin_adapter") as mock_adapter, \
         patch("src.evaluations.ingest_benchmark.ingest_benchmark") as mock_ingest:

        with pytest.raises((TypeError, ValueError)) as exc_info:
            options = IngestionOptions(
                benchmark="atant",
                dataset_path=dataset_file,
                output_root=out_root,
                split="test",
                selection=selection,
                provider="openai",
                model="gpt-4o",
                ingestion_mode="four-pass",
                cache_mode=CacheMode.DISABLED,
                provider_attempts=3,
                validation_attempts=3,
                case_attempts=3,
                workers=1,
                model_context_limit=context_val,
                model_output_limit=output_val,
            )
            run_ingestion(options, {}, output=output_spy)

        assert "unexpected keyword argument" not in str(exc_info.value), (
            f"Test failed with unexpected keyword argument error rather than capability validation error: {exc_info.value}"
        )
        assert isinstance(exc_info.value, exc_type), (
            f"Expected exception type {exc_type.__name__}, got {type(exc_info.value).__name__}: {exc_info.value}"
        )
        assert expected_field.lower() in str(exc_info.value).lower(), (
            f"Expected error message to reference field {expected_field!r}, got {str(exc_info.value)!r}"
        )

        mock_adapter.assert_not_called()
        mock_ingest.assert_not_called()

    assert output_spy.mock_calls == [], "Zero output events permitted on capability validation failure"
    snapshot_after = {p: (p.read_bytes() if p.is_file() else "dir") for p in tmp_path.glob("**/*")}
    assert snapshot_after == snapshot_before, "Zero filesystem mutation permitted on capability validation failure"


def test_phase7a2_atant_legacy_mode_remains_valid_without_capabilities(tmp_path: Path):
    """Prove ATANT legacy mode does not require model_context_limit or model_output_limit."""
    dataset_file = tmp_path / "dataset.json"
    dataset_file.write_text("[]", encoding="utf-8")

    selection = CaseSelection(split="test")
    options = IngestionOptions(
        benchmark="atant",
        dataset_path=dataset_file,
        output_root=tmp_path / "out",
        split="test",
        selection=selection,
        provider="openai",
        model="gpt-4o",
        ingestion_mode="legacy",
        cache_mode=CacheMode.DISABLED,
        provider_attempts=3,
        validation_attempts=3,
        case_attempts=3,
        workers=1,
    )

    with patch("src.evaluations.ingest_benchmark.ingest_benchmark") as mock_ingest:
        mock_ingest.return_value = MagicMock()
        run_ingestion(options, {})
        mock_ingest.assert_called_once()


@pytest.mark.parametrize("benchmark", ["locomo", "longmemeval"])
def test_phase7a2_locomo_and_longmemeval_are_four_pass_only(tmp_path: Path, benchmark: str):
    """Prove LoCoMo and LongMemEval reject legacy mode as unsupported."""
    dataset_file = tmp_path / "dataset.json"
    dataset_file.write_text("[]", encoding="utf-8")

    selection = CaseSelection(split="test")
    options = IngestionOptions(
        benchmark=benchmark,
        dataset_path=dataset_file,
        output_root=tmp_path / "out",
        split="test",
        selection=selection,
        provider="openai",
        model="gpt-4o",
        ingestion_mode="legacy",
        cache_mode=CacheMode.DISABLED,
        provider_attempts=3,
        validation_attempts=3,
        case_attempts=3,
        workers=1,
    )

    with patch("src.evaluations.ingest_benchmark.get_builtin_adapter") as mock_adapter, \
         patch("src.evaluations.ingest_benchmark.ingest_benchmark") as mock_ingest:
        with pytest.raises(ValueError, match=r"unsupported for benchmark"):
            run_ingestion(options, {})

        mock_adapter.assert_not_called()
        mock_ingest.assert_not_called()


# ==============================================================================
# Row 2: End-to-End Capability Propagation
# ==============================================================================


@pytest.mark.parametrize(
    "benchmark_name, spec_func_name, lookup_patch_target",
    [
        ("atant", "_run_atant_four_pass", "src.evaluations.ingestion.builtin_specs.run_atant_four_pass_ingestion"),
        ("locomo", "_run_locomo", "src.evaluations.ingestion.builtin_specs.run_locomo_ingestion"),
        ("longmemeval", "_run_longmemeval", "src.evaluations.ingestion.builtin_specs.run_longmemeval_ingestion"),
    ],
    ids=["atant", "locomo", "longmemeval"],
)
def test_phase7a2_builtin_spec_dispatch_forwards_capabilities(
    tmp_path: Path,
    benchmark_name: str,
    spec_func_name: str,
    lookup_patch_target: str,
):
    """Prove builtin_specs runtime dispatch function forwards model_context_limit and model_output_limit to run_*_ingestion.

    Uses real IngestionRuntimeContext dataclass instance and patches lookup location inside builtin_specs.py.
    Baseline expected: Fails red in Subphase A with AssertionError because builtin_specs does not forward capability kwargs into run_*_ingestion yet.
    """
    from src.evaluations.ingestion import builtin_specs

    spec_fn = getattr(builtin_specs, spec_func_name)

    context = IngestionRuntimeContext(
        dataset_path=tmp_path / "dataset.json",
        output_root=tmp_path / "out",
        selection=CaseSelection(split="test"),
        provider="openai",
        model="gpt-4o",
        workers=1,
        workers_per_key=1,
        total_workers=1,
        authentication_slot_count=1,
        cache_mode=CacheMode.DISABLED,
        provider_attempts=3,
        validation_attempts=3,
        case_attempts=3,
        runtime_options={
            "model_context_limit": 123456,
            "model_output_limit": 65432,
        },
        load_selected_cases=lambda: [],
        create_llm_for_worker=lambda idx: MagicMock(),
        output=MagicMock(),
    )

    with patch(lookup_patch_target) as mock_run_ingestion:
        spec_fn(context)

        mock_run_ingestion.assert_called_once()
        _, kwargs = mock_run_ingestion.call_args
        assert kwargs.get("model_context_limit") == 123456, (
            f"Expected run_*_ingestion to receive model_context_limit=123456, got {kwargs.get('model_context_limit')!r}"
        )
        assert kwargs.get("model_output_limit") == 65432, (
            f"Expected run_*_ingestion to receive model_output_limit=65432, got {kwargs.get('model_output_limit')!r}"
        )


@pytest.mark.parametrize(
    "benchmark_name, runtime_mod_path, run_func_name, factory_func_name",
    [
        ("atant", "src.evaluations.atant_runtime", "run_atant_four_pass_ingestion", "make_atant_pipeline_factory"),
        ("locomo", "src.evaluations.locomo_runtime", "run_locomo_ingestion", "make_locomo_pipeline_factory"),
        ("longmemeval", "src.evaluations.longmemeval_runtime", "run_longmemeval_ingestion", "make_longmemeval_pipeline_factory"),
    ],
    ids=["atant", "locomo", "longmemeval"],
)
def test_phase7a2_run_ingestion_forwards_capabilities_to_pipeline_factory(
    tmp_path: Path,
    benchmark_name: str,
    runtime_mod_path: str,
    run_func_name: str,
    factory_func_name: str,
):
    """Prove run_*_ingestion orchestration functions forward capability limits into make_*_pipeline_factory.

    Baseline expected: Fails red in Subphase A with TypeError because run_*_ingestion functions do not take capability limits yet.
    """
    import importlib
    mod = importlib.import_module(runtime_mod_path)
    run_fn = getattr(mod, run_func_name)

    case_dir = tmp_path / "out"
    case_dir.mkdir(parents=True, exist_ok=True)

    mock_case = BenchmarkCase(
        benchmark=benchmark_name,
        case_id="1",
        display_name="Case 1",
        interactions=(),
    )

    mock_llm = MagicMock()
    mock_llm.model_name = "gpt-4o"

    with patch(f"{runtime_mod_path}.{factory_func_name}") as mock_factory, \
         patch(f"{runtime_mod_path}.run_cases_concurrently") as mock_run_concurrently:

        def fake_run_concurrently(cases, run_case, **kwargs):
            result = run_case(mock_case, 1, 1, 0)
            summary = CaseRunSummary(
                total_cases=1,
                succeeded_cases=1,
                failed_cases=0,
                skipped_interactions=getattr(result, "skipped_count", 0) if result is not None else 0,
                processed_interactions=getattr(result, "processed_count", 0) if result is not None else 0,
                metrics=getattr(result, "metrics", {}) if result is not None else {},
            )
            return ConcurrentRunOutcome(
                summary=summary,
                successful_results=(result,) if result is not None else (),
                case_failures=(),
            )

        mock_run_concurrently.side_effect = fake_run_concurrently

        extra_kwargs = {}
        if benchmark_name == "locomo":
            extra_kwargs["rendering_mode"] = "speaker_caption"

        run_fn(
            cases_to_run=[mock_case],
            base_out_dir=case_dir,
            create_llm_for_worker=lambda idx: mock_llm,
            provider="openai",
            model="gpt-4o",
            workers=1,
            no_cache=True,
            refresh_cache=False,
            provider_attempts=3,
            validation_attempts=3,
            case_attempts=3,
            retry_failed_cases_until_complete=False,
            deferred_retry_config=MagicMock(),
            output=MagicMock(),
            model_context_limit=123456,
            model_output_limit=65432,
            **extra_kwargs,
        )

        mock_factory.assert_called()
        _, kwargs = mock_factory.call_args
        assert kwargs.get("model_context_limit") == 123456
        assert kwargs.get("model_output_limit") == 65432


@pytest.mark.parametrize(
    "benchmark_name, module_path, factory_name",
    [
        ("atant", "src.evaluations.atant_runtime", "make_atant_pipeline_factory"),
        ("locomo", "src.evaluations.locomo_runtime", "make_locomo_pipeline_factory"),
        ("longmemeval", "src.evaluations.longmemeval_runtime", "make_longmemeval_pipeline_factory"),
    ],
    ids=["atant", "locomo", "longmemeval"],
)
def test_phase7a2_capabilities_propagate_through_runtime_factories(
    tmp_path: Path,
    benchmark_name: str,
    module_path: str,
    factory_name: str,
):
    """Prove each benchmark runtime factory closure passes model_context_limit and model_output_limit to create_case_ingestion_pipeline."""
    import importlib
    mod = importlib.import_module(module_path)
    factory_builder = getattr(mod, factory_name)

    dummy_llm = MagicMock()
    dummy_llm.model_name = "gpt-4o"
    dummy_tracker = MagicMock()
    case_dir = tmp_path / f"case_{benchmark_name}"
    case_dir.mkdir(parents=True, exist_ok=True)

    with patch(f"{module_path}.create_case_ingestion_pipeline") as mock_create:
        factory_closure = factory_builder(
            llm=dummy_llm,
            structural_failure_tracker=dummy_tracker,
            model_context_limit=123456,
            model_output_limit=65432,
        )
        factory_closure(case_dir, print)

        mock_create.assert_called_once()
        _, kwargs = mock_create.call_args
        assert kwargs.get("model_context_limit") == 123456
        assert kwargs.get("model_output_limit") == 65432


def test_phase7a2_capabilities_propagate_through_pipeline_factory(tmp_path: Path):
    """Prove create_case_ingestion_pipeline stores model_context_limit and model_output_limit on FourPassIngestionPipeline."""
    dummy_llm = MagicMock()
    dummy_tracker = MagicMock()
    case_dir = tmp_path / "case_dir"
    case_dir.mkdir(parents=True, exist_ok=True)

    pipeline = create_case_ingestion_pipeline(
        llm=dummy_llm,
        case_dir=case_dir,
        log_fn=print,
        structural_failure_tracker=dummy_tracker,
        model_context_limit=123456,
        model_output_limit=65432,
    )

    assert isinstance(pipeline, FourPassIngestionPipeline)
    assert pipeline.model_context_limit == 123456
    assert pipeline.model_output_limit == 65432


def test_phase7a2_capabilities_propagate_from_pipeline_process_turn_to_prune_mappings():
    """Prove FourPassIngestionPipeline.process_turn forwards stored capabilities to prune_mappings."""
    mock_runner = MagicMock()
    pipeline = FourPassIngestionPipeline(
        runner=mock_runner,
        model_context_limit=123456,
        model_output_limit=65432,
        log_fn=print,
    )

    turn = TurnInput(user_text="My name is Alice.", assistant_text="Hello Alice!", history_context="")
    proposed = [{
        "candidate_id": "cand_1",
        "candidate_content": "Alice",
        "candidate_type": "fact",
        "category": "who",
        "tag": "who/name/alice",
    }]

    mock_user_res = MagicMock()
    mock_user_res.concepts = [{"id": "cand_1", "candidate_id": "cand_1", "category": "who"}]
    mock_user_res.extraction_status.value = "LIVE"
    mock_user_res.diagnostics.as_cache_dict.return_value = {}
    mock_user_res.non_memory_tags = []

    mock_asst_res = MagicMock()
    mock_asst_res.concepts = []
    mock_asst_res.extraction_status.value = "LIVE"
    mock_asst_res.diagnostics.as_cache_dict.return_value = {}
    mock_asst_res.non_memory_tags = []

    mock_map_res = MagicMock()
    mock_map_res.mappings = proposed
    mock_map_res.cached = False

    mock_prune_res = PruningStageResult(
        mappings=proposed,
        tags={"who": ["who/name/alice"]},
        cached=False,
        metrics={},
    )

    with patch("src.methods.tag_graph.ingestion.pipeline.extract_user_concepts", return_value=mock_user_res), \
         patch("src.methods.tag_graph.ingestion.pipeline.extract_assistant_concepts", return_value=mock_asst_res), \
         patch("src.methods.tag_graph.ingestion.pipeline.map_concepts", return_value=mock_map_res), \
         patch("src.methods.tag_graph.ingestion.pipeline.prune_mappings", return_value=mock_prune_res) as mock_prune:

        pipeline.process_turn(turn=turn, current_tags=[], enable_deterministic_facts=False)

        mock_prune.assert_called_once()
        _, kwargs = mock_prune.call_args
        assert kwargs.get("model_context_limit") == 123456
        assert kwargs.get("model_output_limit") == 65432


def test_phase7a2_capabilities_propagate_from_prune_mappings_to_resolve_tag_groups():
    """Prove prune_mappings forwards model_context_limit and model_output_limit to resolve_tag_groups."""
    mock_runner = MagicMock()
    proposed = [{
        "candidate_id": "cand_1",
        "candidate_content": "Alice",
        "candidate_type": "fact",
        "category": "who",
        "tag": "who/name/alice",
    }]

    mock_resolution_res = GroupResolutionResult(
        mappings=proposed,
        metrics={},
        cached=False,
    )

    with patch("src.methods.tag_graph.ingestion.pruning.resolve_tag_groups", return_value=mock_resolution_res) as mock_resolve:
        prune_mappings(
            mock_runner,
            proposed_mappings=proposed,
            current_tags=[],
            model_context_limit=123456,
            model_output_limit=65432,
        )

        mock_resolve.assert_called_once()
        _, kwargs = mock_resolve.call_args
        assert kwargs.get("model_context_limit") == 123456
        assert kwargs.get("model_output_limit") == 65432


def test_phase7a2_canary_and_helper_paths_pass_capability_limits():
    """Prove run_canary.py and longmemeval_helpers.py pass exact non-None explicit integer capability limits to pipeline/prune calls."""
    src_root = Path(__file__).resolve().parents[3] / "src"

    # 1. Check run_canary.py AST for FourPassIngestionPipeline construction
    canary_file = src_root / "evaluations" / "canary" / "run_canary.py"
    assert canary_file.is_file()
    canary_tree = ast.parse(canary_file.read_text(encoding="utf-8"))

    canary_pipeline_calls = []
    for node in ast.walk(canary_tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "FourPassIngestionPipeline":
            canary_pipeline_calls.append(node)

    assert len(canary_pipeline_calls) == 1, f"Expected exactly 1 FourPassIngestionPipeline call in run_canary.py, found {len(canary_pipeline_calls)}"
    call_node = canary_pipeline_calls[0]
    kwargs_map = {kw.arg: kw.value for kw in call_node.keywords}
    assert "model_context_limit" in kwargs_map
    assert "model_output_limit" in kwargs_map
    assert isinstance(kwargs_map["model_context_limit"], ast.Constant) and kwargs_map["model_context_limit"].value == 65536
    assert isinstance(kwargs_map["model_output_limit"], ast.Constant) and kwargs_map["model_output_limit"].value == 32768

    # 2. Check longmemeval_helpers.py AST for prune_mappings call
    helper_file = src_root / "evaluations" / "compatibility" / "longmemeval_helpers.py"
    assert helper_file.is_file()
    helper_tree = ast.parse(helper_file.read_text(encoding="utf-8"))

    helper_prune_calls = []
    for node in ast.walk(helper_tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "prune_mappings":
            helper_prune_calls.append(node)

    assert len(helper_prune_calls) == 1, f"Expected exactly 1 prune_mappings call in longmemeval_helpers.py, found {len(helper_prune_calls)}"
    helper_node = helper_prune_calls[0]
    helper_kwargs = {kw.arg: kw.value for kw in helper_node.keywords}
    assert "model_context_limit" in helper_kwargs
    assert "model_output_limit" in helper_kwargs
    assert isinstance(helper_kwargs["model_context_limit"], ast.Constant) and helper_kwargs["model_context_limit"].value == 65536
    assert isinstance(helper_kwargs["model_output_limit"], ast.Constant) and helper_kwargs["model_output_limit"].value == 32768


# ==============================================================================
# Row 3: Configuration-Fingerprint Identity and Exclusion Contracts
# ==============================================================================


@pytest.mark.parametrize(
    "benchmark_name, module_path, func_name",
    [
        ("atant", "src.evaluations.atant_runtime", "validate_and_write_manifest"),
        ("locomo", "src.evaluations.locomo_runtime", "validate_and_write_locomo_manifest"),
    ],
    ids=["atant", "locomo"],
)
def test_phase7a2_runtime_manifest_assembly_captures_capabilities(
    tmp_path: Path,
    benchmark_name: str,
    module_path: str,
    func_name: str,
):
    """Prove benchmark runtime manifest validation captures model_context_limit and model_output_limit in real config fingerprint assembly."""
    import importlib
    mod = importlib.import_module(module_path)
    fn = getattr(mod, func_name)

    case_dir = tmp_path / f"case_{benchmark_name}"
    case_dir.mkdir(parents=True, exist_ok=True)

    with patch("src.evaluations.ingestion.manifest.compute_config_fingerprint") as mock_fingerprint:
        mock_fingerprint.return_value = "dummy_fingerprint"

        if benchmark_name == "atant":
            fn(
                case_dir=case_dir,
                case_id="c1",
                ingestion_mode="four-pass",
                prompt_hashes={},
                resume=False,
                provider="openai",
                model="gpt-4o",
                model_context_limit=123456,
                model_output_limit=65432,
            )
        else:
            fn(
                case_dir=case_dir,
                case_id="c1",
                rendering_mode="default",
                resume=False,
                prompt_hashes={},
                provider="openai",
                model="gpt-4o",
                model_context_limit=123456,
                model_output_limit=65432,
            )

        mock_fingerprint.assert_called()
        config_data = mock_fingerprint.call_args[0][0]
        assert config_data.get("model_context_limit") == 123456
        assert config_data.get("model_output_limit") == 65432


def test_phase7a2_longmemeval_runtime_manifest_assembly_captures_capabilities(tmp_path: Path):
    """Prove LongMemEval runtime manifest assembly inside run_longmemeval_ingestion captures capability limits.

    Baseline expected: Fails red in Subphase A with TypeError because run_longmemeval_ingestion does not take capability limits yet.
    """
    from src.evaluations import longmemeval_runtime

    case_dir = tmp_path / "out"
    case_dir.mkdir(parents=True, exist_ok=True)

    mock_case = BenchmarkCase(
        benchmark="longmemeval",
        case_id="c1",
        display_name="Case 1",
        interactions=(),
    )

    mock_llm = MagicMock()
    mock_llm.model_name = "gpt-4o"

    with patch("src.evaluations.ingestion.manifest.compute_config_fingerprint") as mock_fingerprint, \
         patch("src.evaluations.longmemeval_runtime.run_cases_concurrently") as mock_run_concurrently:

        mock_fingerprint.return_value = "dummy_fingerprint"

        def fake_run_concurrently(cases, run_case, **kwargs):
            result = run_case(mock_case, 1, 1, 0)
            summary = CaseRunSummary(
                total_cases=1,
                succeeded_cases=1,
                failed_cases=0,
                skipped_interactions=getattr(result, "skipped_count", 0) if result is not None else 0,
                processed_interactions=getattr(result, "processed_count", 0) if result is not None else 0,
                metrics=getattr(result, "metrics", {}) if result is not None else {},
            )
            return ConcurrentRunOutcome(
                summary=summary,
                successful_results=(result,) if result is not None else (),
                case_failures=(),
            )

        mock_run_concurrently.side_effect = fake_run_concurrently

        longmemeval_runtime.run_longmemeval_ingestion(
            cases_to_run=[mock_case],
            base_out_dir=case_dir,
            create_llm_for_worker=lambda idx: mock_llm,
            provider="openai",
            model="gpt-4o",
            workers=1,
            no_cache=True,
            refresh_cache=False,
            provider_attempts=3,
            validation_attempts=3,
            case_attempts=3,
            retry_failed_cases_until_complete=False,
            deferred_retry_config=MagicMock(),
            output=MagicMock(),
            model_context_limit=123456,
            model_output_limit=65432,
        )

        mock_fingerprint.assert_called()
        config_data = mock_fingerprint.call_args[0][0]
        assert config_data.get("model_context_limit") == 123456
        assert config_data.get("model_output_limit") == 65432


def _assemble_runtime_config(
    benchmark_name: str,
    case_dir: Path,
    context_limit: int,
    output_limit: int,
) -> dict:
    """Helper to invoke the real runtime manifest/config assembly path once and return captured config_data."""
    captured = []

    def mock_compute_fp(cfg):
        captured.append(cfg)
        return compute_config_fingerprint(cfg)

    prompt_hashes = extraction_prompt_hashes()

    with patch("src.evaluations.ingestion.manifest.compute_config_fingerprint", side_effect=mock_compute_fp):
        if benchmark_name == "atant":
            from src.evaluations.atant_runtime import validate_and_write_manifest
            validate_and_write_manifest(
                case_dir=case_dir,
                case_id="c1",
                ingestion_mode="four-pass",
                prompt_hashes=prompt_hashes,
                resume=False,
                provider="openai",
                model="gpt-4o",
                model_context_limit=context_limit,
                model_output_limit=output_limit,
            )
        elif benchmark_name == "locomo":
            from src.evaluations.locomo_runtime import validate_and_write_locomo_manifest
            validate_and_write_locomo_manifest(
                case_dir=case_dir,
                case_id="c1",
                rendering_mode="default",
                resume=False,
                prompt_hashes=prompt_hashes,
                provider="openai",
                model="gpt-4o",
                model_context_limit=context_limit,
                model_output_limit=output_limit,
            )
        elif benchmark_name == "longmemeval":
            from src.evaluations.longmemeval_runtime import run_longmemeval_ingestion
            mock_case = BenchmarkCase(
                benchmark="longmemeval",
                case_id="c1",
                display_name="Case 1",
                interactions=(),
            )
            mock_llm = MagicMock()
            mock_llm.model_name = "gpt-4o"
            with patch("src.evaluations.longmemeval_runtime.run_cases_concurrently") as mock_rc:
                def fake_rc(cases, run_case, **kwargs):
                    result = run_case(mock_case, 1, 1, 0)
                    summary = CaseRunSummary(
                        total_cases=1,
                        succeeded_cases=1,
                        failed_cases=0,
                        skipped_interactions=getattr(result, "skipped_count", 0) if result is not None else 0,
                        processed_interactions=getattr(result, "processed_count", 0) if result is not None else 0,
                        metrics=getattr(result, "metrics", {}) if result is not None else {},
                    )
                    return ConcurrentRunOutcome(
                        summary=summary,
                        successful_results=(result,) if result is not None else (),
                        case_failures=(),
                    )
                mock_rc.side_effect = fake_rc

                run_longmemeval_ingestion(
                    cases_to_run=[mock_case],
                    base_out_dir=case_dir,
                    create_llm_for_worker=lambda idx: mock_llm,
                    provider="openai",
                    model="gpt-4o",
                    workers=1,
                    no_cache=True,
                    refresh_cache=False,
                    provider_attempts=3,
                    validation_attempts=3,
                    case_attempts=3,
                    retry_failed_cases_until_complete=False,
                    deferred_retry_config=MagicMock(),
                    output=MagicMock(),
                    model_context_limit=context_limit,
                    model_output_limit=output_limit,
                )

    assert len(captured) == 1, f"Expected exactly 1 config captured for {benchmark_name}, got {len(captured)}"
    return captured[0]


@pytest.mark.parametrize("benchmark_name", ["atant", "locomo", "longmemeval"])
def test_phase7a2_real_config_fingerprint_capabilities_independence_and_resume_rejection(
    tmp_path: Path,
    benchmark_name: str,
):
    """Prove real benchmark config assembly captures context/output limits, alters fingerprint independently, and rejects resume on single-field change.

    Invokes real runtime assembly 4 separate times into distinct directories without dictionary unpacking fallbacks.
    Baseline expected: Fails red in Subphase A with TypeError because real runtime assembly functions do not take capability limits yet.
    """
    dir_base = tmp_path / "case_base"
    dir_base.mkdir(parents=True, exist_ok=True)
    dir_same = tmp_path / "case_same"
    dir_same.mkdir(parents=True, exist_ok=True)
    dir_context = tmp_path / "case_context"
    dir_context.mkdir(parents=True, exist_ok=True)
    dir_output = tmp_path / "case_output"
    dir_output.mkdir(parents=True, exist_ok=True)

    # 1. Four separate runtime assembly invocations
    cfg_base = _assemble_runtime_config(benchmark_name, dir_base, 65536, 32768)
    cfg_same = _assemble_runtime_config(benchmark_name, dir_same, 65536, 32768)
    cfg_context = _assemble_runtime_config(benchmark_name, dir_context, 128000, 32768)
    cfg_output = _assemble_runtime_config(benchmark_name, dir_output, 65536, 16384)

    # 2. Capability value assertions on captured dicts
    assert cfg_base.get("model_context_limit") == 65536
    assert cfg_base.get("model_output_limit") == 32768
    assert cfg_same.get("model_context_limit") == 65536
    assert cfg_same.get("model_output_limit") == 32768
    assert cfg_context.get("model_context_limit") == 128000
    assert cfg_context.get("model_output_limit") == 32768
    assert cfg_output.get("model_context_limit") == 65536
    assert cfg_output.get("model_output_limit") == 16384

    # 3. Structural difference assertions
    assert cfg_same == cfg_base
    assert cfg_context["model_context_limit"] != cfg_base["model_context_limit"]
    assert {k: v for k, v in cfg_context.items() if k != "model_context_limit"} == {k: v for k, v in cfg_base.items() if k != "model_context_limit"}
    assert cfg_output["model_output_limit"] != cfg_base["model_output_limit"]
    assert {k: v for k, v in cfg_output.items() if k != "model_output_limit"} == {k: v for k, v in cfg_base.items() if k != "model_output_limit"}

    # 4. Fingerprint stability & independence
    fp_base = compute_config_fingerprint(cfg_base)
    fp_same = compute_config_fingerprint(cfg_same)
    fp_context = compute_config_fingerprint(cfg_context)
    fp_output = compute_config_fingerprint(cfg_output)

    assert fp_same == fp_base
    assert fp_context != fp_base
    assert fp_output != fp_base
    assert fp_output != fp_context

    # 5. Manifest construction using captured baseline fields (preserves note_identity_version, e.g. reserved_slots_v1 for LongMemEval)
    base_manifest = IngestionManifest(
        manifest_version=2,
        benchmark=benchmark_name,
        case_id="c1",
        ingestion_mode="four-pass",
        rendering_mode=cfg_base.get("rendering_mode", "default"),
        input_modality="text",
        pipeline_version="four_pass_hierarchical_v2",
        prompt_hashes=cfg_base["prompt_hashes"],
        provider=cfg_base.get("provider", "openai"),
        model=cfg_base.get("model", "gpt-4o"),
        config_fingerprint=fp_base,
        note_identity_version=cfg_base["note_identity_version"],
    )

    snapshot_before = {p: (p.read_bytes() if p.is_file() else "dir") for p in tmp_path.glob("**/*")}

    # Validate resume rejection for context-only runtime capture
    with pytest.raises(ValueError, match="mismatching configuration fingerprint"):
        validate_manifest_for_resume(
            base_manifest,
            expected_benchmark=benchmark_name,
            expected_mode="four-pass",
            expected_case_id="c1",
            expected_provider=cfg_base.get("provider", "openai"),
            expected_model=cfg_base.get("model", "gpt-4o"),
            expected_pipeline_version="four_pass_hierarchical_v2",
            expected_hashes=cfg_base["prompt_hashes"],
            expected_config_fingerprint=fp_context,
            expected_note_identity_version=cfg_base["note_identity_version"],
        )

    # Validate resume rejection for output-only runtime capture
    with pytest.raises(ValueError, match="mismatching configuration fingerprint"):
        validate_manifest_for_resume(
            base_manifest,
            expected_benchmark=benchmark_name,
            expected_mode="four-pass",
            expected_case_id="c1",
            expected_provider=cfg_base.get("provider", "openai"),
            expected_model=cfg_base.get("model", "gpt-4o"),
            expected_pipeline_version="four_pass_hierarchical_v2",
            expected_hashes=cfg_base["prompt_hashes"],
            expected_config_fingerprint=fp_output,
            expected_note_identity_version=cfg_base["note_identity_version"],
        )

    snapshot_after = {p: (p.read_bytes() if p.is_file() else "dir") for p in tmp_path.glob("**/*")}
    assert snapshot_after == snapshot_before, "Zero filesystem mutation allowed during resume validation"


def test_phase7a2_real_semantic_exclusion_contract():
    """Exclusion contract: capabilities do not alter prompt hashes, group prompts, or semantic group keys."""
    hashes_before = extraction_prompt_hashes()
    assert "model_context_limit" not in hashes_before
    assert "model_output_limit" not in hashes_before

    # Construct ambiguous proposed mappings requiring LLM group resolution
    proposed = [
        {
            "candidate_id": "c1",
            "candidate_content": "Alice Smith",
            "candidate_type": "fact",
            "category": "who",
            "tag": "who/name/alice",
        },
        {
            "candidate_id": "c2",
            "candidate_content": "Alice S.",
            "candidate_type": "fact",
            "category": "who",
            "tag": "who/name/alice_smith",
        },
    ]

    groups = build_tag_resolution_groups(
        proposed_mappings=proposed,
        current_tags=["who/name/alice_smith"],
    )
    assert len(groups) == 1
    group = groups[0]
    assert group.deterministic_outcome is None, "Group must be ambiguous to reach LLM resolver"

    # 1. Assert group.group_key is non-empty 64-character lowercase hex string matching compute_group_key
    group_key = group.group_key
    assert isinstance(group_key, str) and len(group_key) == 64
    assert group_key == group_key.lower()
    expected_key = compute_group_key(group, proposed)
    assert group_key == expected_key

    # 2. Verify group key calculation is identical across runs
    verify_group_key(group, proposed)
    assert group.group_key == group_key

    # 3. Exercise resolve_tag_groups twice with different capability pairs and capture stage runner prompts via mock_runner.run
    mock_runner = MagicMock()
    mock_res = MagicMock()
    mock_res.cached = False
    mock_res.parsed = {
        "resolutions": [
            {
                "candidate_ids": ["c1", "c2"],
                "tag": "who/name/alice",
                "decision": "retain_proposed",
                "reason": "canonical semantic concept match",
            }
        ]
    }

    captured_prompts = []

    def fake_run(stage, prompt, **kwargs):
        captured_prompts.append(prompt)
        if "validator" in kwargs and kwargs["validator"]:
            kwargs["validator"](mock_res.parsed)
        return mock_res

    mock_runner.run.side_effect = fake_run

    # Run 1: context=65536, output=32768
    resolve_tag_groups(
        groups=groups,
        proposed_mappings=proposed,
        current_tags=["who/name/alice_smith"],
        stage_runner=mock_runner,
        model_context_limit=65536,
        model_output_limit=32768,
    )

    # Run 2: context=128000, output=16384
    resolve_tag_groups(
        groups=groups,
        proposed_mappings=proposed,
        current_tags=["who/name/alice_smith"],
        stage_runner=mock_runner,
        model_context_limit=128000,
        model_output_limit=16384,
    )

    # 4. Assert mock_runner.run was called twice and captured prompts are byte-identical & capability-free
    assert mock_runner.run.call_count == 2
    assert len(captured_prompts) == 2
    assert captured_prompts[0] == captured_prompts[1]
    assert "65536" not in captured_prompts[0]
    assert "32768" not in captured_prompts[0]
    assert "128000" not in captured_prompts[0]
    assert "16384" not in captured_prompts[0]

    hashes_after = extraction_prompt_hashes()
    assert hashes_after == hashes_before


@pytest.mark.parametrize(
    "benchmark,patch_target",
    [
        ("atant", "src.evaluations.atant_runtime.create_case_ingestion_pipeline"),
        ("locomo", "src.evaluations.locomo_runtime.create_case_ingestion_pipeline"),
        ("longmemeval", "src.evaluations.longmemeval_runtime.create_case_ingestion_pipeline"),
    ],
)
@pytest.mark.parametrize(
    "omitted_field,explicit_kwargs",
    [
        ("model_context_limit", {"model_output_limit": 32768}),
        ("model_output_limit", {"model_context_limit": 65536}),
    ],
    ids=["missing_context", "missing_output"],
)
def test_phase7a2_factories_require_explicit_capabilities(
    benchmark: str,
    patch_target: str,
    omitted_field: str,
    explicit_kwargs: dict,
):
    """Signatures of make_atant_pipeline_factory, make_locomo_pipeline_factory, and make_longmemeval_pipeline_factory must require explicit model_context_limit and model_output_limit without default values.

    For every parameter node:
    - require signature default for omitted_field to be inspect.Parameter.empty;
    - supply the other capability explicitly;
    - assert omission raises TypeError;
    - patch create_case_ingestion_pipeline at the runtime module's lookup location;
    - assert the patched constructor receives zero calls.
    """
    import inspect

    if benchmark == "atant":
        from src.evaluations.atant_runtime import make_atant_pipeline_factory as factory
    elif benchmark == "locomo":
        from src.evaluations.locomo_runtime import make_locomo_pipeline_factory as factory
    else:
        from src.evaluations.longmemeval_runtime import make_longmemeval_pipeline_factory as factory

    sig = inspect.signature(factory)
    assert omitted_field in sig.parameters, f"{benchmark} factory missing {omitted_field} parameter"

    assert sig.parameters[omitted_field].default == inspect.Parameter.empty, (
        f"{benchmark} factory {omitted_field} has unsafe fallback default {sig.parameters[omitted_field].default}"
    )

    with patch(patch_target) as mock_pipeline_create:
        with pytest.raises(TypeError):
            factory(llm=MagicMock(), structural_failure_tracker=MagicMock(), **explicit_kwargs)
        assert mock_pipeline_create.call_count == 0, f"{benchmark} factory called create_case_ingestion_pipeline despite missing {omitted_field}"


@pytest.mark.parametrize("test_case", ["missing_context", "missing_output", "none_context", "none_output"])
def test_phase7a2_locomo_manifest_requires_capabilities(tmp_path: Path, test_case: str):
    """LoCoMo four-pass-only manifest assembly requires explicit integer model_context_limit and model_output_limit.

    Strengthened boundary:
    - require signature default for omitted_field to be inspect.Parameter.empty;
    - independently test omission of each argument;
    - independently test explicit None for each argument;
    - require the correct TypeError/ValueError boundary and field name;
    - patch src.evaluations.ingestion.manifest.compute_config_fingerprint and assert zero calls;
    - compare complete filesystem structure and bytes before and after rejection.
    """
    import inspect
    from src.evaluations.locomo_runtime import validate_and_write_locomo_manifest

    sig = inspect.signature(validate_and_write_locomo_manifest)
    if test_case == "missing_context":
        assert sig.parameters["model_context_limit"].default == inspect.Parameter.empty, (
            "validate_and_write_locomo_manifest model_context_limit must be inspect.Parameter.empty"
        )
    elif test_case == "missing_output":
        assert sig.parameters["model_output_limit"].default == inspect.Parameter.empty, (
            "validate_and_write_locomo_manifest model_output_limit must be inspect.Parameter.empty"
        )

    case_dir = tmp_path / "locomo_manifest_test"
    case_dir.mkdir(parents=True, exist_ok=True)
    snapshot_before = {p: (p.read_bytes() if p.is_file() else "dir") for p in tmp_path.glob("**/*")}

    base_kwargs = {
        "case_dir": case_dir,
        "case_id": "c1",
        "rendering_mode": "default",
        "resume": False,
        "prompt_hashes": {},
        "provider": "openai",
        "model": "gpt-4o",
    }

    if test_case == "missing_context":
        kwargs = {**base_kwargs, "model_output_limit": 32768}
        expected_field = "model_context_limit"
    elif test_case == "missing_output":
        kwargs = {**base_kwargs, "model_context_limit": 65536}
        expected_field = "model_output_limit"
    elif test_case == "none_context":
        kwargs = {**base_kwargs, "model_context_limit": None, "model_output_limit": 32768}
        expected_field = "model_context_limit"
    elif test_case == "none_output":
        kwargs = {**base_kwargs, "model_context_limit": 65536, "model_output_limit": None}
        expected_field = "model_output_limit"

    with patch("src.evaluations.ingestion.manifest.compute_config_fingerprint") as mock_fp:
        mock_fp.return_value = "dummy_fingerprint"
        with pytest.raises((TypeError, ValueError)) as exc_info:
            validate_and_write_locomo_manifest(**kwargs)
        assert expected_field in str(exc_info.value), f"Exception message must name missing field '{expected_field}', got: {exc_info.value}"
        assert mock_fp.call_count == 0, "compute_config_fingerprint must not be called when capabilities are missing/None"

    snapshot_after = {p: (p.read_bytes() if p.is_file() else "dir") for p in tmp_path.glob("**/*")}
    assert snapshot_after == snapshot_before, "Zero filesystem mutation allowed during manifest capability validation failure"


@pytest.mark.parametrize(
    "mode,test_case",
    [
        ("four-pass", "missing_context"),
        ("four-pass", "missing_output"),
        ("four-pass", "none_context"),
        ("four-pass", "none_output"),
    ],
)
def test_phase7a2_atant_manifest_four_pass_rejection(tmp_path: Path, mode: str, test_case: str):
    """ATANT manifest assembly four-pass rejection: parameterize four-pass rejection for missing/None context and missing/None output."""
    from src.evaluations.atant_runtime import validate_and_write_manifest

    case_dir = tmp_path / "atant_manifest_4p"
    case_dir.mkdir(parents=True, exist_ok=True)
    snapshot_before = {p: (p.read_bytes() if p.is_file() else "dir") for p in tmp_path.glob("**/*")}

    base_kwargs = {
        "case_dir": case_dir,
        "case_id": "c1",
        "ingestion_mode": "four-pass",
        "prompt_hashes": {},
        "resume": False,
    }

    if test_case == "missing_context":
        kwargs = {**base_kwargs, "model_output_limit": 32768}
        expected_field = "model_context_limit"
    elif test_case == "missing_output":
        kwargs = {**base_kwargs, "model_context_limit": 65536}
        expected_field = "model_output_limit"
    elif test_case == "none_context":
        kwargs = {**base_kwargs, "model_context_limit": None, "model_output_limit": 32768}
        expected_field = "model_context_limit"
    elif test_case == "none_output":
        kwargs = {**base_kwargs, "model_context_limit": 65536, "model_output_limit": None}
        expected_field = "model_output_limit"

    with patch("src.evaluations.ingestion.manifest.compute_config_fingerprint") as mock_fp:
        mock_fp.return_value = "dummy_fingerprint"
        with pytest.raises((TypeError, ValueError)) as exc_info:
            validate_and_write_manifest(**kwargs)
        assert expected_field in str(exc_info.value), f"Exception message must name missing field '{expected_field}', got: {exc_info.value}"
        assert mock_fp.call_count == 0, "compute_config_fingerprint must not be called on invalid four-pass capabilities"

    snapshot_after = {p: (p.read_bytes() if p.is_file() else "dir") for p in tmp_path.glob("**/*")}
    assert snapshot_after == snapshot_before, "Zero filesystem mutation allowed during ATANT four-pass manifest capability rejection"


def test_phase7a2_atant_manifest_legacy_omission_validity(tmp_path: Path):
    """ATANT manifest assembly legacy omission: legacy mode remains valid without capabilities and does not fabricate capability fields into config_data."""
    from src.evaluations.atant_runtime import validate_and_write_manifest

    case_dir = tmp_path / "atant_manifest_leg"
    case_dir.mkdir(parents=True, exist_ok=True)

    captured_config_data = []

    with patch("src.evaluations.ingestion.manifest.compute_config_fingerprint") as mock_fp:
        mock_fp.side_effect = lambda cfg: captured_config_data.append(cfg) or "dummy_fp"
        validate_and_write_manifest(
            case_dir=case_dir,
            case_id="c1",
            ingestion_mode="legacy",
            prompt_hashes={},
            resume=False,
            model_context_limit=None,
            model_output_limit=None,
        )
        assert mock_fp.call_count == 1, "compute_config_fingerprint must be called during valid legacy manifest assembly"

    assert len(captured_config_data) == 1
    cfg_data = captured_config_data[0]
    assert "model_context_limit" not in cfg_data, "Legacy config_data must not contain fabricated model_context_limit"
    assert "model_output_limit" not in cfg_data, "Legacy config_data must not contain fabricated model_output_limit"


def test_phase7a2_longmemeval_compatibility_path_capabilities(tmp_path: Path):
    """LongMemEval direct compatibility path must pass model_context_limit=65_536 and model_output_limit=32_768 explicitly to create_case_ingestion_pipeline via _process_one_case_impl."""
    from src.evaluations.longmemeval_runtime import _process_one_case_impl
    from src.evaluations.benchmarking.contracts import BenchmarkCase
    from src.evaluations.ingestion.runner import BenchmarkIngestionRunner

    mock_case = BenchmarkCase(
        benchmark="longmemeval",
        case_id="c1",
        display_name="Case 1",
        interactions=(),
    )
    mock_llm = MagicMock()
    mock_llm.model_name = "gpt-4o"

    captured_pipeline_kwargs = []

    def fake_create_pipeline(*args, **kwargs):
        captured_pipeline_kwargs.append(kwargs)
        return MagicMock()

    original_init = BenchmarkIngestionRunner.__init__
    captured_runners = []

    def fake_runner_init(self, *args, **kwargs):
        captured_runners.append(self)
        original_init(self, *args, **kwargs)

    with patch("src.evaluations.ingestion.pipeline_factory.create_case_ingestion_pipeline", side_effect=fake_create_pipeline), \
         patch.object(BenchmarkIngestionRunner, "__init__", fake_runner_init), \
         patch.object(BenchmarkIngestionRunner, "ingest_case") as mock_ingest:

        mock_ingest.return_value = MagicMock(processed_count=1, skipped_count=0, metrics={})

        _process_one_case_impl(
            case=mock_case,
            base_out_dir=tmp_path,
            llm=mock_llm,
            provider="openai",
            no_cache=True,
            refresh_cache=False,
            verbose=False,
        )

        assert len(captured_runners) == 1, "Expected BenchmarkIngestionRunner to be instantiated in _process_one_case_impl"
        runner_instance = captured_runners[0]
        # Execute the local pipeline_factory closure created inside _process_one_case_impl
        runner_instance.pipeline_factory(tmp_path / "c1", lambda m: None)

    assert len(captured_pipeline_kwargs) == 1, f"Expected 1 call to create_case_ingestion_pipeline, got {len(captured_pipeline_kwargs)}"
    kwargs = captured_pipeline_kwargs[0]
    assert kwargs.get("model_context_limit") == 65536, f"Expected model_context_limit=65536 in compatibility path, got {kwargs.get('model_context_limit')}"
    assert kwargs.get("model_output_limit") == 32768, f"Expected model_output_limit=32768 in compatibility path, got {kwargs.get('model_output_limit')}"
