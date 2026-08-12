import pytest
from pathlib import Path
from unittest.mock import MagicMock

from src.evaluations.ingest_benchmark import (
    environment_api_keys,
    load_environment_file,
    main,
    normalize_api_keys,
    parse_ingestion_args,
    run_ingestion,
    select_api_key_range,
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
    assert parsed.request_timeout == 145.0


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


def test_ingest_cli_parses_inclusive_api_key_range():
    parsed = parse_ingestion_args([
        "--benchmark", "longmemeval",
        "--dataset", "dummy_dataset.json",
        "--output-root", "dummy_out",
        "--provider", "openai",
        "--api-key-start", "2",
        "--api-key-end", "5",
    ])

    assert parsed.api_key_start == 2
    assert parsed.api_key_end == 5


def test_load_environment_file_preserves_exported_values(tmp_path):
    dotenv = tmp_path / ".env"
    dotenv.write_text(
        "OPENAI_API_KEY_1=\"file-one\"\n"
        "OPENAI_API_KEY_2='file-two'\n"
        "IGNORED LINE\n",
        encoding="utf-8",
    )
    environ = {"OPENAI_API_KEY_1": "exported-one"}

    load_environment_file(dotenv, environ=environ)

    assert environ == {
        "OPENAI_API_KEY_1": "exported-one",
        "OPENAI_API_KEY_2": "file-two",
    }


def test_environment_api_keys_uses_numeric_order_and_singular_fallback():
    assert environment_api_keys(
        "openai",
        environ={
            "OPENAI_API_KEY_10": "ten",
            "OPENAI_API_KEY_2": "two",
            "OPENAI_API_KEY_1": "one",
            "OPENAI_API_KEY": "singular-is-ignored",
        },
    ) == ("one", "two", "ten")
    assert environment_api_keys(
        "openai",
        environ={"OPENAI_API_KEY": "singular"},
    ) == ("singular",)


@pytest.mark.parametrize(
    ("start", "end", "expected"),
    [
        (None, None, ("one", "two", "three", "four")),
        (2, 3, ("two", "three")),
        (None, 2, ("one", "two")),
        (3, None, ("three", "four")),
        (4, 4, ("four",)),
    ],
)
def test_select_api_key_range_is_one_based_and_inclusive(
    start,
    end,
    expected,
):
    assert select_api_key_range(
        ("one", "two", "three", "four"),
        start=start,
        end=end,
    ) == expected


@pytest.mark.parametrize(
    ("keys", "start", "end", "message"),
    [
        ((), 1, 1, "requires at least one resolved API key"),
        (("one",), 0, 1, "start must be at least 1"),
        (("one",), 1, 0, "end must be at least 1"),
        (("one", "two"), 2, 1, "start must not be greater"),
        (("one", "two"), 1, 3, "exceeds the 2 resolved API keys"),
    ],
)
def test_select_api_key_range_rejects_invalid_ranges(
    keys,
    start,
    end,
    message,
):
    with pytest.raises(ValueError, match=message):
        select_api_key_range(keys, start=start, end=end)


def test_environment_api_key_range_is_applied_after_numeric_order(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(
        "src.evaluations.ingest_benchmark.REPOSITORY_ROOT",
        tmp_path,
    )
    for index, value in enumerate(
        ("first-secret", "second-secret", "third-secret"),
        start=1,
    ):
        monkeypatch.setenv(f"OPENAI_API_KEY_{index}", value)

    captured = {}
    summary = MagicMock(total_cases=0, succeeded_cases=0, failed_cases=0)
    dataset = tmp_path / "dataset.json"
    dataset.write_text("[]", encoding="utf-8")

    def fake_run_ingestion(options, runtime_options, *, output):
        captured["keys"] = options.api_keys
        captured["primary"] = runtime_options["api_key"]
        return summary

    monkeypatch.setattr(
        "src.evaluations.ingest_benchmark.run_ingestion",
        fake_run_ingestion,
    )

    main([
        "--benchmark", "longmemeval",
        "--dataset", str(dataset),
        "--output-root", str(tmp_path / "output"),
        "--provider", "openai",
        "--model", "test-model",
        "--api-key-start", "2",
        "--api-key-end", "3",
    ])

    assert captured == {
        "keys": ("second-secret", "third-secret"),
        "primary": "second-secret",
    }


def test_explicit_cli_api_keys_override_environment(
    monkeypatch,
    tmp_path,
):
    captured = {}
    summary = MagicMock(total_cases=0, succeeded_cases=0, failed_cases=0)
    dataset = tmp_path / "dataset.json"
    dataset.write_text("[]", encoding="utf-8")
    monkeypatch.setenv("OPENAI_API_KEY_1", "environment-secret")

    def fake_run_ingestion(options, runtime_options, *, output):
        captured["keys"] = options.api_keys
        return summary

    monkeypatch.setattr(
        "src.evaluations.ingest_benchmark.run_ingestion",
        fake_run_ingestion,
    )

    main([
        "--benchmark", "longmemeval",
        "--dataset", str(dataset),
        "--output-root", str(tmp_path / "output"),
        "--provider", "openai",
        "--model", "test-model",
        "--api-key", "explicit-secret",
    ])

    assert captured["keys"] == ("explicit-secret",)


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
    monkeypatch.setattr(
        "src.evaluations.ingest_benchmark.REPOSITORY_ROOT",
        tmp_path,
    )
    captured = {}
    summary = MagicMock(total_cases=0, succeeded_cases=0, failed_cases=0)

    def fake_run_ingestion(options, runtime_options, *, output):
        captured["options"] = options
        captured["runtime_options"] = runtime_options
        captured["output"] = output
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
    assert "--api-key-start" in help_text
    assert "--api-key-end" in help_text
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


def test_request_timeout_can_be_overridden():
    parsed = parse_ingestion_args([
        "--benchmark", "longmemeval",
        "--dataset", "dummy_dataset.json",
        "--output-root", "dummy_out",
        "--provider", "openai",
        "--request-timeout", "240",
    ])

    assert parsed.request_timeout == 240.0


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
    assert parsed.deferred_max_attempts == 3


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
        "--deferred-max-attempts", "5",
    ])

    assert parsed.deferred_initial_wait == 30.0
    assert parsed.deferred_backoff_multiplier == 1.5
    assert parsed.deferred_max_wait == 180.0
    assert parsed.deferred_max_attempts == 5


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
