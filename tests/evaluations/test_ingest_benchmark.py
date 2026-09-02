from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.benchmarks.contracts import BenchmarkCase
from src.commands.ingestion_options import IngestionOptions
from src.benchmarks.selection import CaseSelection
from src.ingestion.contracts import CacheMode
from src.ingestion.results import CaseRunSummary
from src.commands.ingest_benchmark import parse_ingestion_args, run_ingestion


def _adapter(name):
    adapter = MagicMock()
    adapter.name = name
    case = BenchmarkCase(
        benchmark=name,
        case_id="case-1",
        display_name="case-1",
        interactions=(),
    )
    adapter.load_cases.return_value = [case]
    adapter.output_case_name.return_value = "case-1"
    return adapter


def make_ingestion_options(**kwargs) -> IngestionOptions:
    defaults = dict(
        benchmark="longmemeval",
        dataset_path=Path("/tmp/ds"),
        output_root=Path("/tmp/out"),
        split="default",
        selection=CaseSelection(),
        provider="openai",
        model="gpt-4o",
        workers=1,
        ingestion_mode=None,
        cache_mode=CacheMode.DEFAULT,
        provider_attempts=3,
        validation_attempts=3,
        case_attempts=3,
        rendering_mode=None,
        model_context_limit=65536,
        model_output_limit=32768,
    )
    defaults.update(kwargs)
    return IngestionOptions(**defaults)


def test_default_capability_resolution(monkeypatch):
    mock_ingest = MagicMock(return_value=MagicMock())
    monkeypatch.setattr("src.commands.ingest_benchmark.run_normalized_ingestion", mock_ingest)
    monkeypatch.setattr("src.commands.ingest_benchmark.get_builtin_adapter", _adapter)

    benchmarks_and_expected = [
        ("longmemeval", "four-pass", "default"),
        ("atant", "four-pass", "default"),
        ("locomo", "four-pass", "speaker_caption"),
    ]

    for bm, expected_mode, expected_rendering in benchmarks_and_expected:
        mock_ingest.reset_mock()
        opts = make_ingestion_options(
            benchmark=bm,
            ingestion_mode=None,
            rendering_mode=None,
        )
        run_ingestion(opts, {})

        assert mock_ingest.call_count == 1
        method = mock_ingest.call_args.kwargs["method"]
        assert method.name == expected_mode
        assert method.settings.source_identity["rendering_mode"] == expected_rendering


def test_run_ingestion_returns_summary_without_publishing_completion(monkeypatch):
    summary = CaseRunSummary(
        total_cases=1,
        succeeded_cases=1,
        failed_cases=0,
        skipped_interactions=0,
        processed_interactions=1,
    )
    ingest = MagicMock(return_value=summary)
    output = MagicMock()
    monkeypatch.setattr(
        "src.commands.ingest_benchmark.run_normalized_ingestion",
        ingest,
    )
    monkeypatch.setattr(
        "src.commands.ingest_benchmark.get_builtin_adapter",
        _adapter,
    )

    result = run_ingestion(make_ingestion_options(), {}, output=output)

    assert result == summary
    output.run_completed.assert_not_called()


def test_cache_mode_forwarding():
    base_args = [
        "--benchmark", "longmemeval",
        "--dataset", "/path/to/ds",
        "--output-root", "/path/to/out",
        "--provider", "openai",
    ]

    # default
    args_default = parse_ingestion_args(base_args)
    assert not args_default.no_cache
    assert not args_default.refresh_cache

    # --no-cache
    args_no_cache = parse_ingestion_args(base_args + ["--no-cache"])
    assert args_no_cache.no_cache
    assert not args_no_cache.refresh_cache

    # --refresh-cache
    args_refresh = parse_ingestion_args(base_args + ["--refresh-cache"])
    assert not args_refresh.no_cache
    assert args_refresh.refresh_cache

    # Mutually exclusive test
    with pytest.raises(SystemExit):
        parse_ingestion_args(base_args + ["--no-cache", "--refresh-cache"])


def test_legacy_restrictions():
    def make_legacy_opts(**kwargs):
        return make_ingestion_options(
            benchmark="atant",
            ingestion_mode="legacy",
            **kwargs,
        )

    # Legacy mode is completely removed and rejected early
    with pytest.raises(
        ValueError, match="Requested ingestion mode 'legacy' is unsupported"
    ):
        run_ingestion(make_legacy_opts(), {})


def test_legacy_rejection_has_no_runtime_side_effects(monkeypatch):
    get_adapter = MagicMock()
    ingest = MagicMock()
    monkeypatch.setattr(
        "src.commands.ingest_benchmark.get_builtin_adapter",
        get_adapter,
    )
    monkeypatch.setattr(
        "src.commands.ingest_benchmark.ingest_benchmark",
        ingest,
    )
    options = make_ingestion_options(
        benchmark="atant",
        ingestion_mode="legacy",
        api_keys=("KEY_A", "KEY_B"),
    )

    with pytest.raises(
        ValueError, match="Requested ingestion mode 'legacy' is unsupported"
    ):
        run_ingestion(options, {})

    get_adapter.assert_not_called()
    ingest.assert_not_called()


def test_provider_and_rendering_options(monkeypatch):
    mock_ingest = MagicMock(return_value=MagicMock())
    monkeypatch.setattr("src.commands.ingest_benchmark.run_normalized_ingestion", mock_ingest)
    monkeypatch.setattr("src.commands.ingest_benchmark.get_builtin_adapter", _adapter)
    get_llm = MagicMock(return_value=object())
    monkeypatch.setattr("src.llm.factory.get_llm", get_llm)

    opts = make_ingestion_options(
        benchmark="locomo",
        ingestion_mode="four-pass",
        rendering_mode="speaker_caption",
        api_keys=("test_key",),
    )
    runtime_opts = {
        "url": "http://localhost:1234",
        "no_json_mode": True,
    }

    run_ingestion(opts, runtime_opts)

    assert mock_ingest.call_count == 1
    config = mock_ingest.call_args.args[0]
    method = mock_ingest.call_args.kwargs["method"]
    assert method.settings.source_identity["rendering_mode"] == "speaker_caption"
    config.create_worker_client(0)
    get_llm.assert_called_once_with(
        "openai",
        "gpt-4o",
        api_key="test_key",
        base_url="http://localhost:1234",
        json_mode=False,
        request_timeout_seconds=145.0,
    )


def test_retry_failed_cases_option_is_forwarded(monkeypatch):
    mock_ingest = MagicMock(return_value=MagicMock())
    monkeypatch.setattr(
        "src.commands.ingest_benchmark.run_normalized_ingestion",
        mock_ingest,
    )
    monkeypatch.setattr(
        "src.commands.ingest_benchmark.get_builtin_adapter",
        _adapter,
    )
    options = make_ingestion_options(
        retry_failed_cases_until_complete=True,
        deferred_initial_wait_seconds=30,
        deferred_backoff_multiplier=1.5,
        deferred_max_wait_seconds=180,
        deferred_max_attempts=5,
    )

    run_ingestion(options, {})

    config = mock_ingest.call_args.args[0]
    assert config.retry_failed_cases_until_complete is True
    assert config.deferred_retry_config.initial_wait_seconds == 30
    assert config.deferred_retry_config.backoff_multiplier == 1.5
    assert config.deferred_retry_config.max_wait_seconds == 180
    assert config.deferred_retry_config.max_attempts == 5
