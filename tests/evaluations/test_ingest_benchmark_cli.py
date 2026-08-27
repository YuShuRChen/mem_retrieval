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
    assert main(args) == 1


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
    assert main(args) == 1


def test_case_run_summary_status_properties():
    from src.evaluations.benchmarking.runtime_contracts import CaseRunSummary

    # Complete run
    complete = CaseRunSummary(
        total_cases=10,
        succeeded_cases=10,
        failed_cases=0,
        skipped_interactions=0,
        processed_interactions=10,
    )
    assert complete.is_complete is True
    assert complete.has_failures is False
    assert complete.is_partial is False
    assert complete.is_total_failure is False

    # Partial run with failures
    partial = CaseRunSummary(
        total_cases=10,
        succeeded_cases=8,
        failed_cases=2,
        skipped_interactions=0,
        processed_interactions=8,
        failed_case_ids=("c-1", "c-2"),
    )
    assert partial.is_complete is False
    assert partial.has_failures is True
    assert partial.is_partial is True
    assert partial.is_total_failure is False

    # Total failure
    total_fail = CaseRunSummary(
        total_cases=10,
        succeeded_cases=0,
        failed_cases=10,
        skipped_interactions=0,
        processed_interactions=0,
        failed_case_ids=tuple(f"c-{i}" for i in range(10)),
    )
    assert total_fail.is_complete is False
    assert total_fail.has_failures is True
    assert total_fail.is_partial is False
    assert total_fail.is_total_failure is True

    # Empty run (0 cases)
    empty = CaseRunSummary(
        total_cases=0,
        succeeded_cases=0,
        failed_cases=0,
        skipped_interactions=0,
        processed_interactions=0,
    )
    assert empty.is_complete is False
    assert empty.has_failures is False
    assert empty.is_partial is False
    assert empty.is_total_failure is False


def test_ingest_cli_exits_zero_on_all_cases_succeeded(monkeypatch, tmp_path):
    from src.evaluations.benchmarking.runtime_contracts import CaseRunSummary

    dataset = tmp_path / "dataset.json"
    dataset.write_text("[]", encoding="utf-8")
    summary = CaseRunSummary(
        total_cases=5,
        succeeded_cases=5,
        failed_cases=0,
        skipped_interactions=0,
        processed_interactions=5,
    )

    monkeypatch.setattr(
        "src.evaluations.ingest_benchmark.run_ingestion",
        lambda options, runtime_options, *, output: summary,
    )

    exit_code = main([
        "--benchmark", "longmemeval",
        "--dataset", str(dataset),
        "--output-root", str(tmp_path / "output"),
        "--provider", "openai",
        "--model", "test-model",
        "--api-key", "test-key",
    ])
    assert exit_code == 0


def test_ingest_cli_exits_two_on_terminal_failures(monkeypatch, tmp_path):
    from src.evaluations.benchmarking.runtime_contracts import CaseRunSummary

    dataset = tmp_path / "dataset.json"
    dataset.write_text("[]", encoding="utf-8")
    summary = CaseRunSummary(
        total_cases=5,
        succeeded_cases=3,
        failed_cases=2,
        skipped_interactions=0,
        processed_interactions=3,
        failed_case_ids=("conv-2", "conv-5"),
    )

    monkeypatch.setattr(
        "src.evaluations.ingest_benchmark.run_ingestion",
        lambda options, runtime_options, *, output: summary,
    )

    exit_code = main([
        "--benchmark", "longmemeval",
        "--dataset", str(dataset),
        "--output-root", str(tmp_path / "output"),
        "--provider", "openai",
        "--model", "test-model",
        "--api-key", "test-key",
    ])
    assert exit_code == 2


def test_ingest_cli_exits_one_on_missing_dataset(tmp_path):
    exit_code = main([
        "--benchmark", "longmemeval",
        "--dataset", str(tmp_path / "nonexistent.json"),
        "--output-root", str(tmp_path / "output"),
        "--provider", "openai",
        "--model", "test-model",
        "--api-key", "test-key",
    ])
    assert exit_code == 1


def test_ingest_cli_exits_one_on_zero_selected_cases(monkeypatch, tmp_path):
    dataset = tmp_path / "dataset.json"
    dataset.write_text("[]", encoding="utf-8")

    def mock_run_ingestion(options, runtime_options, *, output):
        raise ValueError("No benchmark cases matched the requested selection for benchmark 'longmemeval'.")

    monkeypatch.setattr(
        "src.evaluations.ingest_benchmark.run_ingestion",
        mock_run_ingestion,
    )

    exit_code = main([
        "--benchmark", "longmemeval",
        "--dataset", str(dataset),
        "--output-root", str(tmp_path / "output"),
        "--provider", "openai",
        "--model", "test-model",
        "--api-key", "test-key",
    ])
    assert exit_code == 1


def test_ingest_cli_output_close_called_on_all_paths(monkeypatch, tmp_path):
    from src.evaluations.benchmarking.runtime_contracts import CaseRunSummary

    dataset = tmp_path / "dataset.json"
    dataset.write_text("[]", encoding="utf-8")
    closed_calls = 0

    from src.evaluations.ingestion.terminal_output import TerminalIngestionOutput
    original_close = TerminalIngestionOutput.close

    def tracking_close(self):
        nonlocal closed_calls
        closed_calls += 1
        return original_close(self)

    monkeypatch.setattr(
        "src.evaluations.ingestion.terminal_output.TerminalIngestionOutput.close",
        tracking_close,
    )

    # Path 1: Success (exit 0)
    monkeypatch.setattr(
        "src.evaluations.ingest_benchmark.run_ingestion",
        lambda options, runtime_options, *, output: CaseRunSummary(
            total_cases=1, succeeded_cases=1, failed_cases=0,
            skipped_interactions=0, processed_interactions=1,
        ),
    )
    assert main([
        "--benchmark", "longmemeval",
        "--dataset", str(dataset),
        "--output-root", str(tmp_path / "output"),
        "--provider", "openai",
        "--model", "test-model",
        "--api-key", "test-key",
    ]) == 0
    assert closed_calls == 1

    # Path 2: Terminal failure (exit 2)
    monkeypatch.setattr(
        "src.evaluations.ingest_benchmark.run_ingestion",
        lambda options, runtime_options, *, output: CaseRunSummary(
            total_cases=1, succeeded_cases=0, failed_cases=1,
            skipped_interactions=0, processed_interactions=0,
            failed_case_ids=("case-1",),
        ),
    )
    assert main([
        "--benchmark", "longmemeval",
        "--dataset", str(dataset),
        "--output-root", str(tmp_path / "output"),
        "--provider", "openai",
        "--model", "test-model",
        "--api-key", "test-key",
    ]) == 2
    assert closed_calls == 2

    # Path 3: Exception (exit 1)
    monkeypatch.setattr(
        "src.evaluations.ingest_benchmark.run_ingestion",
        MagicMock(side_effect=RuntimeError("unexpected crash")),
    )
    assert main([
        "--benchmark", "longmemeval",
        "--dataset", str(dataset),
        "--output-root", str(tmp_path / "output"),
        "--provider", "openai",
        "--model", "test-model",
        "--api-key", "test-key",
    ]) == 1
    assert closed_calls == 3


def test_ingest_cli_exits_two_on_total_failure(monkeypatch, tmp_path):
    from src.evaluations.benchmarking.runtime_contracts import CaseRunSummary

    dataset = tmp_path / "dataset.json"
    dataset.write_text("[]", encoding="utf-8")
    summary = CaseRunSummary(
        total_cases=4,
        succeeded_cases=0,
        failed_cases=4,
        skipped_interactions=0,
        processed_interactions=0,
        failed_case_ids=("c-1", "c-2", "c-3", "c-4"),
    )

    monkeypatch.setattr(
        "src.evaluations.ingest_benchmark.run_ingestion",
        lambda options, runtime_options, *, output: summary,
    )

    exit_code = main([
        "--benchmark", "longmemeval",
        "--dataset", str(dataset),
        "--output-root", str(tmp_path / "output"),
        "--provider", "openai",
        "--model", "test-model",
        "--api-key", "test-key",
    ])
    assert exit_code == 2
    assert summary.is_total_failure is True
    assert summary.is_complete is False


def test_ingest_cli_exits_one_on_zero_total_cases_summary(monkeypatch, tmp_path):
    from src.evaluations.benchmarking.runtime_contracts import CaseRunSummary

    dataset = tmp_path / "dataset.json"
    dataset.write_text("[]", encoding="utf-8")
    summary = CaseRunSummary(
        total_cases=0,
        succeeded_cases=0,
        failed_cases=0,
        skipped_interactions=0,
        processed_interactions=0,
    )

    monkeypatch.setattr(
        "src.evaluations.ingest_benchmark.run_ingestion",
        lambda options, runtime_options, *, output: summary,
    )

    exit_code = main([
        "--benchmark", "longmemeval",
        "--dataset", str(dataset),
        "--output-root", str(tmp_path / "output"),
        "--provider", "openai",
        "--model", "test-model",
        "--api-key", "test-key",
    ])
    assert exit_code == 1


def test_ingest_cli_exits_one_on_zero_selected_cases_atant_legacy(monkeypatch, tmp_path):
    from src.evaluations.atant_legacy_runtime import run_atant_legacy_ingestion

    dataset = tmp_path / "dataset.jsonl"
    dataset.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="No benchmark cases matched"):
        run_atant_legacy_ingestion(
            dataset_path=dataset,
            base_out_dir=tmp_path / "out",
            split=None,
            limit=None,
            provider="dummy",
            model="dummy-model",
        )

    # Also test via main() CLI dispatch
    exit_code = main([
        "--benchmark", "atant",
        "--ingestion-mode", "legacy",
        "--dataset", str(dataset),
        "--output-root", str(tmp_path / "out"),
        "--provider", "openai",
        "--model", "gpt-4o",
        "--api-key", "test-key",
    ])
    assert exit_code == 1


def test_ingest_cli_parser_error_raises_system_exit_two():
    with pytest.raises(SystemExit) as exc_info:
        main(["--not-a-real-option"])
    assert exc_info.value.code == 2
