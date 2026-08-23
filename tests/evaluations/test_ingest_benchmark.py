from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.evaluations.cli_contracts import CacheMode, CaseSelection, IngestionOptions
from src.evaluations.benchmarking.runtime_contracts import CaseRunSummary
from src.evaluations.ingest_benchmark import parse_ingestion_args, run_ingestion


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
    monkeypatch.setattr("src.evaluations.ingest_benchmark.ingest_benchmark", mock_ingest)
    monkeypatch.setattr("src.evaluations.ingest_benchmark.get_builtin_adapter", lambda name: MagicMock(name=name))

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
        _, kwargs = mock_ingest.call_args
        assert kwargs["ingestion_mode"] == expected_mode
        assert kwargs["runtime_options"]["rendering_mode"] == expected_rendering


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
        "src.evaluations.ingest_benchmark.ingest_benchmark",
        ingest,
    )
    monkeypatch.setattr(
        "src.evaluations.ingest_benchmark.get_builtin_adapter",
        lambda name: MagicMock(name=name),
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

    # Test start_index
    with pytest.raises(ValueError, match="--start-index"):
        run_ingestion(make_legacy_opts(selection=CaseSelection(start_index=1)), {})

    # Test end_index
    with pytest.raises(ValueError, match="--end-index"):
        run_ingestion(make_legacy_opts(selection=CaseSelection(end_index=10)), {})

    # Test workers != 1
    with pytest.raises(ValueError, match="--workers"):
        run_ingestion(make_legacy_opts(workers=2), {})

    # Test refresh cache
    with pytest.raises(ValueError, match="--refresh-cache"):
        run_ingestion(make_legacy_opts(cache_mode=CacheMode.REFRESH), {})

    # Test custom retries
    with pytest.raises(ValueError, match="--provider-attempts"):
        run_ingestion(make_legacy_opts(provider_attempts=5), {})

    with pytest.raises(ValueError, match="--validation-attempts"):
        run_ingestion(make_legacy_opts(validation_attempts=4), {})

    with pytest.raises(ValueError, match="--case-attempts"):
        run_ingestion(make_legacy_opts(case_attempts=2), {})

    with pytest.raises(
        ValueError,
        match="--retry-failed-cases-until-complete",
    ):
        run_ingestion(
            make_legacy_opts(
                retry_failed_cases_until_complete=True,
            ),
            {},
        )

    for field, value, flag in (
        (
            "deferred_initial_wait_seconds",
            30,
            "--deferred-initial-wait",
        ),
        (
            "deferred_backoff_multiplier",
            1.5,
            "--deferred-backoff-multiplier",
        ),
        (
            "deferred_max_wait_seconds",
            300,
            "--deferred-max-wait",
        ),
    ):
        with pytest.raises(ValueError, match=flag):
            run_ingestion(
                make_legacy_opts(
                    retry_failed_cases_until_complete=True,
                    **{field: value},
                ),
                {},
            )

    with pytest.raises(ValueError, match="multiple --api-key values"):
        run_ingestion(
            make_legacy_opts(api_keys=("KEY_A", "KEY_B")),
            {},
        )


def test_legacy_multikey_rejection_has_no_runtime_side_effects(monkeypatch):
    get_adapter = MagicMock()
    ingest = MagicMock()
    monkeypatch.setattr(
        "src.evaluations.ingest_benchmark.get_builtin_adapter",
        get_adapter,
    )
    monkeypatch.setattr(
        "src.evaluations.ingest_benchmark.ingest_benchmark",
        ingest,
    )
    options = make_ingestion_options(
        benchmark="atant",
        ingestion_mode="legacy",
        api_keys=("KEY_A", "KEY_B"),
    )

    with pytest.raises(ValueError, match="multiple --api-key values"):
        run_ingestion(options, {})

    get_adapter.assert_not_called()
    ingest.assert_not_called()


def test_provider_and_rendering_options(monkeypatch):
    mock_ingest = MagicMock(return_value=MagicMock())
    monkeypatch.setattr("src.evaluations.ingest_benchmark.ingest_benchmark", mock_ingest)
    monkeypatch.setattr("src.evaluations.ingest_benchmark.get_builtin_adapter", lambda name: MagicMock())

    opts = make_ingestion_options(
        benchmark="locomo",
        ingestion_mode="four-pass",
        rendering_mode="speaker_caption",
    )
    runtime_opts = {
        "api_key": "test_key",
        "url": "http://localhost:1234",
        "no_json_mode": True,
    }

    run_ingestion(opts, runtime_opts)

    assert mock_ingest.call_count == 1
    _, kwargs = mock_ingest.call_args
    assert kwargs["runtime_options"] == {
        "api_key": "test_key",
        "url": "http://localhost:1234",
        "no_json_mode": True,
        "api_keys": (),
        "rendering_mode": "speaker_caption",
        "retry_failed_cases_until_complete": False,
        "deferred_initial_wait_seconds": 120.0,
        "deferred_backoff_multiplier": 2.0,
        "deferred_max_wait_seconds": 600.0,
        "deferred_max_attempts": 3,
        "model_context_limit": 65536,
        "model_output_limit": 32768,
    }


def test_retry_failed_cases_option_is_forwarded(monkeypatch):
    mock_ingest = MagicMock(return_value=MagicMock())
    monkeypatch.setattr(
        "src.evaluations.ingest_benchmark.ingest_benchmark",
        mock_ingest,
    )
    monkeypatch.setattr(
        "src.evaluations.ingest_benchmark.get_builtin_adapter",
        lambda _name: MagicMock(),
    )
    options = make_ingestion_options(
        retry_failed_cases_until_complete=True,
        deferred_initial_wait_seconds=30,
        deferred_backoff_multiplier=1.5,
        deferred_max_wait_seconds=180,
        deferred_max_attempts=5,
    )

    run_ingestion(options, {})

    _, kwargs = mock_ingest.call_args
    assert (
        kwargs["runtime_options"][
            "retry_failed_cases_until_complete"
        ]
        is True
    )
    assert kwargs["runtime_options"]["deferred_initial_wait_seconds"] == 30
    assert kwargs["runtime_options"]["deferred_backoff_multiplier"] == 1.5
    assert kwargs["runtime_options"]["deferred_max_wait_seconds"] == 180
    assert kwargs["runtime_options"]["deferred_max_attempts"] == 5
