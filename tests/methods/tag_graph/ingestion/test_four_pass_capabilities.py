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

from src.benchmarks.contracts import BenchmarkCase
from src.ingestion.results import CaseRunSummary
from src.commands.ingestion_options import IngestionOptions
from src.benchmarks.selection import CaseSelection
from src.ingestion.contracts import CacheMode
from src.commands.ingest_benchmark import main, parse_ingestion_args, run_ingestion
from src.ingestion.concurrent_runtime import ConcurrentRunOutcome
from src.methods.tag_graph.ingestion.manifest import (
    IngestionManifest,
    compute_config_fingerprint,
    validate_manifest_for_resume,
)
from src.methods.tag_graph.ingestion.identity import (
    extraction_prompt_hashes,
)
from src.ingestion.output import IngestionOutput
from src.methods.tag_graph.ingestion.pipeline_factory import create_case_ingestion_pipeline
from src.methods.tag_graph.ingestion.contracts import (
    FOUR_PASS_PIPELINE_VERSION,
    TurnInput,
)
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

    with patch("src.commands.ingest_benchmark.TerminalIngestionOutput"), \
         patch("src.commands.ingest_benchmark.run_ingestion") as mock_run_ingestion:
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

    adapter = MagicMock()
    adapter.name = "atant"
    adapter.load_cases.return_value = [
        BenchmarkCase(
            benchmark="atant",
            case_id="one",
            display_name="one",
            interactions=(),
        )
    ]
    adapter.output_case_name.return_value = "one"
    with patch(
        "src.commands.ingest_benchmark.get_builtin_adapter",
        return_value=adapter,
    ), patch(
        "src.commands.ingest_benchmark.run_normalized_ingestion"
    ) as mock_ingest:
        mock_ingest.return_value = MagicMock()
        run_ingestion(options, {})

        mock_ingest.assert_called_once()
        method = mock_ingest.call_args.kwargs["method"]
        assert method.settings.model_context_limit == 123456
        assert method.settings.model_output_limit == 65432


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

    with patch("src.commands.ingest_benchmark.get_builtin_adapter") as mock_adapter, \
         patch("src.commands.ingest_benchmark.ingest_benchmark") as mock_ingest:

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


@pytest.mark.parametrize("benchmark", ["atant", "locomo", "longmemeval"])
def test_phase7a2_all_benchmarks_reject_legacy_mode(tmp_path: Path, benchmark: str):
    """Prove all benchmarks reject legacy mode as unsupported."""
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

    with patch("src.commands.ingest_benchmark.get_builtin_adapter") as mock_adapter, \
         patch("src.commands.ingest_benchmark.ingest_benchmark") as mock_ingest:
        with pytest.raises(ValueError, match=r"unsupported for benchmark"):
            run_ingestion(options, {})

        mock_adapter.assert_not_called()
        mock_ingest.assert_not_called()


# ==============================================================================
# Row 2: End-to-End Capability Propagation
# ==============================================================================


@pytest.mark.parametrize(
    "benchmark_name",
    ["atant", "locomo", "longmemeval"],
)
def test_phase7a2_ingest_benchmark_forwards_capabilities(
    tmp_path: Path,
    benchmark_name: str,
):
    """Prove ingest_benchmark forwards model_context_limit and model_output_limit to run_ingestion."""
    from src.benchmarks.bootstrap import get_builtin_adapter
    from src.benchmarks.selection import CaseSelection
    from src.ingestion.contracts import CacheMode
    from src.commands.ingest_benchmark import ingest_benchmark

    adapter = get_builtin_adapter(benchmark_name)
    mock_case = BenchmarkCase(benchmark=benchmark_name, case_id="1", display_name="Case 1", interactions=())

    with patch.object(adapter, "load_cases", return_value=[mock_case]), \
         patch("src.commands.ingest_benchmark.run_normalized_ingestion") as mock_run:
        ingest_benchmark(
            adapter=adapter,
            dataset_path=tmp_path / "dataset.json",
            output_root=tmp_path / "out",
            selection=CaseSelection(split="test"),
            ingestion_mode="four-pass",
            provider="openai",
            model="gpt-4o",
            workers=1,
            cache_mode=CacheMode.DISABLED,
            runtime_options={
                "model_context_limit": 123456,
                "model_output_limit": 65432,
            },
        )

        mock_run.assert_called_once()
        method = mock_run.call_args.kwargs["method"]
        assert method.settings.model_context_limit == 123456
        assert method.settings.model_output_limit == 65432


@pytest.mark.parametrize("benchmark_name", ["atant", "locomo", "longmemeval"])
def test_phase7a2_run_ingestion_forwards_capabilities_to_pipeline_factory(
    tmp_path: Path,
    benchmark_name: str,
):
    """Prove run_ingestion forwards capability limits into create_case_ingestion_pipeline."""
    from src.benchmarks.bootstrap import get_builtin_adapter
    from src.benchmarks.ingestion_builtins import build_builtin_ingestion_profile_registry
    from src.ingestion.contracts import CacheMode
    from src.ingestion.contracts import IngestionRunConfig
    from src.ingestion.deferred_runtime import DeferredRetryConfig
    from src.ingestion.output import NullIngestionOutput
    from src.ingestion.runtime import run_ingestion
    from src.methods.tag_graph.ingestion.method import FourPassIngestionMethod
    from src.methods.tag_graph.ingestion.settings import FourPassIngestionSettings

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

    with patch("src.methods.tag_graph.ingestion.method.create_case_ingestion_pipeline") as mock_pipeline_create, \
         patch("src.ingestion.runtime.run_cases_concurrently") as mock_run_concurrently:

        def fake_run_concurrently(cases, run_case, **kwargs):
            run_case(cases[0], 1, 1, 0)
            summary = CaseRunSummary(
                total_cases=1,
                succeeded_cases=1,
                failed_cases=0,
                skipped_interactions=0,
                processed_interactions=0,
                metrics={},
            )
            return ConcurrentRunOutcome(
                summary=summary,
                successful_results=(),
                case_failures=(),
            )

        mock_run_concurrently.side_effect = fake_run_concurrently

        adapter = get_builtin_adapter(benchmark_name)
        profile = build_builtin_ingestion_profile_registry().get(benchmark_name)
        rendering_mode = "speaker_caption" if benchmark_name == "locomo" else "default"
        normalized_cases = profile.to_ingestion_inputs(
            (mock_case,),
            rendering_mode=rendering_mode,
            artifact_name_for=adapter.output_case_name,
        )

        source_identity = {
            "rendering_mode": rendering_mode,
            "input_modality": profile.input_modality_resolver(rendering_mode),
            "note_identity_version": profile.source_normalization_version,
        }
        settings = FourPassIngestionSettings(
            provider="openai",
            model="gpt-4o",
            cache_mode=CacheMode.DEFAULT,
            provider_attempts=3,
            validation_attempts=3,
            model_context_limit=123456,
            model_output_limit=65432,
            source_identity=source_identity,
        )
        context = IngestionRunConfig(
            source=benchmark_name,
            cases=normalized_cases,
            output_root=case_dir,
            workers_per_slot=1,
            total_workers=1,
            authentication_slot_count=1,
            case_attempts=3,
            create_worker_client=lambda idx: mock_llm,
            output=NullIngestionOutput(),
            retry_failed_cases_until_complete=False,
            deferred_retry_config=DeferredRetryConfig(),
        )
        run_ingestion(context, method=FourPassIngestionMethod(settings=settings))

        mock_pipeline_create.assert_called()
        _, kwargs = mock_pipeline_create.call_args
        assert kwargs.get("model_context_limit") == 123456
        assert kwargs.get("model_output_limit") == 65432


def test_phase7a2_capabilities_propagate_through_runtime_factories(tmp_path: Path):
    """Prove FourPassIngestionMethod pipeline factory passes model_context_limit and model_output_limit to create_case_ingestion_pipeline."""
    from src.methods.tag_graph.ingestion.method import FourPassIngestionMethod
    from src.methods.tag_graph.ingestion.settings import FourPassIngestionSettings
    from src.ingestion.contracts import (
        CacheMode,
        CaseIngestionContext,
        IngestionCaseInput,
        IngestionRunConfig,
    )
    from src.ingestion.deferred_runtime import DeferredRetryConfig
    from src.ingestion.output import NullIngestionOutput

    settings = FourPassIngestionSettings(
        provider="openai",
        model="gpt-4o",
        cache_mode=CacheMode.DEFAULT,
        provider_attempts=3,
        validation_attempts=3,
        model_context_limit=123456,
        model_output_limit=65432,
    )
    method = FourPassIngestionMethod(settings=settings)
    dummy_llm = MagicMock()
    dummy_llm.model_name = "gpt-4o"
    case_dir = tmp_path / "case_test"
    case_dir.mkdir(parents=True, exist_ok=True)

    with patch("src.methods.tag_graph.ingestion.method.create_case_ingestion_pipeline") as mock_create:
        ctx = CaseIngestionContext(
            client=dummy_llm,
            case_dir=case_dir,
            log_fn=print,
        )
        config = IngestionRunConfig(
            source="test",
            cases=(),
            output_root=tmp_path,
            workers_per_slot=1,
            total_workers=1,
            authentication_slot_count=1,
            case_attempts=1,
            create_worker_client=lambda _worker_id: dummy_llm,
            output=NullIngestionOutput(),
            retry_failed_cases_until_complete=False,
            deferred_retry_config=DeferredRetryConfig(),
        )
        method_run = method.start_run(config)
        method_run.ingest_case(
            IngestionCaseInput(
                source="test",
                case_id="case_test",
                artifact_name="case_test",
                turns=(),
            ),
            ctx,
        )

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


def test_phase7a2_canary_path_passes_capability_limits():
    """Prove run_canary.py passes explicit integer capability limits."""
    src_root = Path(__file__).resolve().parents[4] / "src"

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

# ==============================================================================
# Row 3: Configuration-Fingerprint Identity and Exclusion Contracts
# ==============================================================================


@pytest.mark.parametrize("benchmark_name", ["atant", "locomo", "longmemeval"])
def test_phase7a2_runtime_manifest_assembly_captures_capabilities(
    tmp_path: Path,
    benchmark_name: str,
):
    """Prove benchmark runtime manifest validation captures model_context_limit and model_output_limit in real config fingerprint assembly."""
    from src.methods.tag_graph.ingestion.manifest import validate_and_write_ingestion_manifest
    case_dir = tmp_path / f"case_{benchmark_name}"
    case_dir.mkdir(parents=True, exist_ok=True)

    with patch("src.methods.tag_graph.ingestion.manifest.compute_config_fingerprint") as mock_fingerprint:
        mock_fingerprint.return_value = "dummy_fingerprint"
        validate_and_write_ingestion_manifest(
            case_dir=case_dir,
            case_id="c1",
            benchmark=benchmark_name,
            ingestion_mode="four-pass",
            pipeline_version=FOUR_PASS_PIPELINE_VERSION,
            prompt_hashes={},
            rendering_mode="speaker_caption" if benchmark_name == "locomo" else "default",
            input_modality="caption-augmented-text" if benchmark_name == "locomo" else "text",
            note_identity_version="compact_v0" if benchmark_name == "locomo" else "reserved_slots_v1",
            provider="openai",
            model="gpt-4o",
            resume=False,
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

    with patch("src.methods.tag_graph.ingestion.manifest.compute_config_fingerprint", side_effect=mock_compute_fp):
        from src.methods.tag_graph.ingestion.manifest import validate_and_write_ingestion_manifest
        validate_and_write_ingestion_manifest(
            case_dir=case_dir,
            case_id="c1",
            benchmark=benchmark_name,
            ingestion_mode="four-pass",
            pipeline_version=FOUR_PASS_PIPELINE_VERSION,
            prompt_hashes=prompt_hashes,
            rendering_mode="speaker_caption" if benchmark_name == "locomo" else "default",
            input_modality="caption-augmented-text" if benchmark_name == "locomo" else "text",
            note_identity_version="compact_v0" if benchmark_name == "locomo" else "reserved_slots_v1",
            provider="openai",
            model="gpt-4o",
            resume=False,
            model_context_limit=context_limit,
            model_output_limit=output_limit,
        )

    assert len(captured) == 1, f"Expected exactly 1 config captured for {benchmark_name}, got {len(captured)}"
    return captured[0]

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
    "omitted_field",
    [
        "model_context_limit",
        "model_output_limit",
    ],
    ids=["missing_context", "missing_output"],
)
def test_phase7a2_factories_require_explicit_capabilities(
    omitted_field: str,
):
    """create_case_ingestion_pipeline must require explicit model_context_limit and model_output_limit without default values."""
    import inspect
    from src.methods.tag_graph.ingestion.pipeline_factory import create_case_ingestion_pipeline

    sig = inspect.signature(create_case_ingestion_pipeline)
    assert omitted_field in sig.parameters
    assert sig.parameters[omitted_field].default == inspect.Parameter.empty


@pytest.mark.parametrize("test_case", ["missing_context", "missing_output", "none_context", "none_output"])
def test_phase7a2_manifest_requires_capabilities(tmp_path: Path, test_case: str):
    """validate_and_write_ingestion_manifest requires explicit integer model_context_limit and model_output_limit."""
    import inspect
    from src.methods.tag_graph.ingestion.manifest import validate_and_write_ingestion_manifest

    sig = inspect.signature(validate_and_write_ingestion_manifest)
    if test_case == "missing_context":
        assert sig.parameters["model_context_limit"].default == inspect.Parameter.empty
    elif test_case == "missing_output":
        assert sig.parameters["model_output_limit"].default == inspect.Parameter.empty

    case_dir = tmp_path / "manifest_test"
    case_dir.mkdir(parents=True, exist_ok=True)
    snapshot_before = {p: (p.read_bytes() if p.is_file() else "dir") for p in tmp_path.glob("**/*")}

    base_kwargs = {
        "case_dir": case_dir,
        "case_id": "c1",
        "benchmark": "locomo",
        "ingestion_mode": "four-pass",
        "pipeline_version": FOUR_PASS_PIPELINE_VERSION,
        "prompt_hashes": {},
        "rendering_mode": "default",
        "input_modality": "text",
        "note_identity_version": "compact_v0",
        "provider": "openai",
        "model": "gpt-4o",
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

    with patch("src.methods.tag_graph.ingestion.manifest.compute_config_fingerprint") as mock_fp:
        mock_fp.return_value = "dummy_fingerprint"
        with pytest.raises((TypeError, ValueError)) as exc_info:
            validate_and_write_ingestion_manifest(**kwargs)
        assert expected_field in str(exc_info.value), f"Exception message must name missing field '{expected_field}', got: {exc_info.value}"
        assert mock_fp.call_count == 0, "compute_config_fingerprint must not be called when capabilities are missing/None"

    snapshot_after = {p: (p.read_bytes() if p.is_file() else "dir") for p in tmp_path.glob("**/*")}
    assert snapshot_after == snapshot_before, "Zero filesystem mutation allowed during manifest capability validation failure"
