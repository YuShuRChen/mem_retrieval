import pytest
from pathlib import Path
from unittest.mock import MagicMock

from src.evaluations.ingest_benchmark import (
    main,
    normalize_api_keys,
    parse_ingestion_args,
    run_ingestion,
)
from src.evaluations.cli_contracts import IngestionOptions, CaseSelection, CacheMode


def test_ingest_cli_parsing():
    args = [
        "--benchmark", "longmemeval",
        "--dataset", "dummy_dataset.json",
        "--output-root", "dummy_out",
        "--provider", "gemini",
        "--model", "gemini-flash",
        "--workers", "4",
        "--no-cache",
    ]
    parsed = parse_ingestion_args(args)
    assert parsed.benchmark == "longmemeval"
    assert parsed.dataset == "dummy_dataset.json"
    assert parsed.output_root == "dummy_out"
    assert parsed.provider == "gemini"
    assert parsed.model == "gemini-flash"
    assert parsed.workers == 4
    assert parsed.no_cache is True
    assert parsed.refresh_cache is False


def test_ingest_cli_workers_without_explicit_api_key():
    parsed = parse_ingestion_args([
        "--benchmark", "longmemeval",
        "--dataset", "dummy_dataset.json",
        "--output-root", "dummy_out",
        "--provider", "openai",
        "--workers", "8",
    ])

    assert parsed.workers == 8
    assert parsed.api_keys is None


def test_ingest_cli_workers_with_one_explicit_api_key():
    parsed = parse_ingestion_args([
        "--benchmark", "longmemeval",
        "--dataset", "dummy_dataset.json",
        "--output-root", "dummy_out",
        "--provider", "openai",
        "--api-key", "TEST_KEY",
        "--workers", "8",
    ])

    assert parsed.workers == 8
    assert parsed.api_keys == ["TEST_KEY"]


@pytest.mark.parametrize(
    ("keys", "expected"),
    [
        ([], ()),
        (["KEY_A"], ("KEY_A",)),
        (["KEY_A", "KEY_B", "KEY_C"], ("KEY_A", "KEY_B", "KEY_C")),
        (["C", "A", "B"], ("C", "A", "B")),
    ],
)
def test_ingest_cli_normalizes_ordered_api_key_tuple(
    monkeypatch,
    tmp_path,
    keys,
    expected,
):
    captured = {}
    summary = MagicMock(total_cases=0, succeeded_cases=0, failed_cases=0)

    def fake_run_ingestion(options, runtime_options):
        captured["options"] = options
        captured["runtime_options"] = runtime_options
        return summary

    monkeypatch.setattr(
        "src.evaluations.ingest_benchmark.run_ingestion",
        fake_run_ingestion,
    )
    dataset = tmp_path / "dataset.json"
    dataset.write_text("[]", encoding="utf-8")
    args = [
        "--benchmark", "longmemeval",
        "--dataset", str(dataset),
        "--output-root", str(tmp_path / "output"),
        "--provider", "openai",
        "--model", "test-model",
    ]
    for key in keys:
        args.extend(["--api-key", key])

    main(args)

    assert captured["options"].api_keys == expected
    expected_primary = expected[0] if expected else None
    assert captured["runtime_options"]["api_key"] == expected_primary


@pytest.mark.parametrize("empty_key", ["", "   "])
def test_ingest_cli_rejects_empty_api_keys_without_leaking_secrets(
    capsys,
    empty_key,
):
    secrets = ("SECRET_KEY_A", "SECRET_KEY_B")
    with pytest.raises(ValueError) as raised:
        normalize_api_keys([secrets[0], empty_key, secrets[1]])

    captured = capsys.readouterr()
    surfaces = (str(raised.value), captured.out, captured.err)
    assert str(raised.value) == "API keys cannot be empty."
    assert all(
        secret not in surface
        for secret in secrets
        for surface in surfaces
    )


def test_normalize_api_keys_rejects_bare_string():
    with pytest.raises(
        TypeError,
        match="must be provided as a sequence of complete key strings",
    ) as raised:
        normalize_api_keys("SECRET_KEY")

    assert "SECRET_KEY" not in str(raised.value)


def test_ingest_cli_help_has_no_runtime_side_effects(monkeypatch, capsys):
    get_adapter = MagicMock()
    ingest = MagicMock()
    get_default_model = MagicMock()
    monkeypatch.setattr(
        "src.evaluations.ingest_benchmark.get_builtin_adapter",
        get_adapter,
    )
    monkeypatch.setattr(
        "src.evaluations.ingest_benchmark.ingest_benchmark",
        ingest,
    )
    monkeypatch.setattr(
        "src.llm.factory.get_default_model",
        get_default_model,
    )

    with pytest.raises(SystemExit) as raised:
        main(["--help"])

    assert raised.value.code == 0
    get_adapter.assert_not_called()
    ingest.assert_not_called()
    get_default_model.assert_not_called()
    help_text = " ".join(capsys.readouterr().out.split())
    assert "--workers is interpreted as workers per API key" in help_text
    assert "Number of concurrent workers per authentication slot" in help_text
    assert "--retry-failed-cases-until-complete" in help_text
    assert "--deferred-initial-wait" in help_text
    assert "--deferred-backoff-multiplier" in help_text
    assert "--deferred-max-wait" in help_text
    assert "deterministic case failures remain terminal" in help_text


def test_retry_failed_cases_until_complete_defaults_false():
    parsed = parse_ingestion_args([
        "--benchmark", "longmemeval",
        "--dataset", "dummy_dataset.json",
        "--output-root", "dummy_out",
        "--provider", "openai",
    ])

    assert parsed.retry_failed_cases_until_complete is False


def test_retry_failed_cases_until_complete_flag():
    parsed = parse_ingestion_args([
        "--benchmark", "longmemeval",
        "--dataset", "dummy_dataset.json",
        "--output-root", "dummy_out",
        "--provider", "openai",
        "--retry-failed-cases-until-complete",
    ])

    assert parsed.retry_failed_cases_until_complete is True


def test_deferred_retry_timing_defaults():
    parsed = parse_ingestion_args([
        "--benchmark", "longmemeval",
        "--dataset", "dummy_dataset.json",
        "--output-root", "dummy_out",
        "--provider", "openai",
    ])

    assert parsed.deferred_initial_wait == 120.0
    assert parsed.deferred_backoff_multiplier == 2.0
    assert parsed.deferred_max_wait == 600.0


def test_deferred_retry_timing_custom_values():
    parsed = parse_ingestion_args([
        "--benchmark", "longmemeval",
        "--dataset", "dummy_dataset.json",
        "--output-root", "dummy_out",
        "--provider", "openai",
        "--retry-failed-cases-until-complete",
        "--deferred-initial-wait", "30",
        "--deferred-backoff-multiplier", "1.5",
        "--deferred-max-wait", "180",
    ])

    assert parsed.deferred_initial_wait == 30.0
    assert parsed.deferred_backoff_multiplier == 1.5
    assert parsed.deferred_max_wait == 180.0


def test_ingest_cli_locomo_rejection(tmp_path):
    # Locomo must be early-rejected because speaker and multimodal captions are unresolved
    dummy_dataset = tmp_path / "dummy.json"
    dummy_dataset.touch()
    
    args = [
        "--benchmark", "locomo",
        "--dataset", str(dummy_dataset),
        "--output-root", str(tmp_path / "out"),
        "--provider", "gemini",
        "--workers", "1",
    ]
    with pytest.raises(SystemExit):
        main(args)


def test_ingest_cli_invalid_workers(tmp_path):
    dummy_dataset = tmp_path / "dummy.json"
    dummy_dataset.touch()
    
    args = [
        "--benchmark", "longmemeval",
        "--dataset", str(dummy_dataset),
        "--output-root", str(tmp_path / "out"),
        "--provider", "gemini",
        "--workers", "0", # Invalid
    ]
    with pytest.raises(SystemExit):
        main(args)
