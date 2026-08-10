from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.evaluations.atant_to_taggraph import main, translate_atant_args


def test_translate_atant_args_defaults():
    raw_args = ["--provider", "openai"]
    args = translate_atant_args(raw_args)

    assert args[args.index("--benchmark") + 1] == "atant"
    assert args[args.index("--provider") + 1] == "openai"
    assert args[args.index("--model") + 1] == "gpt-oss"
    assert args[args.index("--output-root") + 1] == (
        "data/four_pass_ingestion/atant/all/tag_graph/openai/gpt-oss"
    )
    assert args[args.index("--ingestion-mode") + 1] == "four-pass"


def test_translate_atant_args_legacy():
    raw_args = [
        "--provider", "openai",
        "--model", "gpt-4o",
        "--split", "core",
        "--limit", "3",
        "--no-cache",
        "--ingestion-mode", "legacy",
        "--workers", "1",
    ]
    args = translate_atant_args(raw_args)

    assert args[args.index("--ingestion-mode") + 1] == "legacy"
    assert args[args.index("--split") + 1] == "core"
    assert args[args.index("--limit") + 1] == "3"
    assert "--no-cache" in args
    assert args[args.index("--output-root") + 1] == (
        "data/four_pass_ingestion/atant/core/tag_graph/openai/gpt-4o"
    )


def test_atant_wrapper_forwards_repeated_api_keys():
    args = translate_atant_args([
        "--provider", "openai",
        "--api-key", "KEY_A",
        "--api-key", "KEY_B",
    ])

    assert [
        args[index + 1]
        for index, value in enumerate(args)
        if value == "--api-key"
    ] == ["KEY_A", "KEY_B"]


def test_atant_wrapper_main_delegates(monkeypatch, capsys):
    expected_code = object()
    mock_ingest_main = MagicMock(return_value=expected_code)
    monkeypatch.setattr("src.evaluations.atant_to_taggraph.ingest_main", mock_ingest_main)

    result = main(["--provider", "openai", "--limit", "2"])

    assert mock_ingest_main.call_count == 1
    passed_args = mock_ingest_main.call_args[0][0]
    assert "--benchmark" in passed_args
    assert passed_args[passed_args.index("--benchmark") + 1] == "atant"
    assert passed_args[passed_args.index("--limit") + 1] == "2"

    captured = capsys.readouterr()
    assert result is expected_code
    assert captured.err.count("Warning:") == 1
    assert "src.evaluations.atant_to_taggraph is deprecated" in captured.err


def test_atant_wrapper_forwards_help(monkeypatch, capsys):
    expected_code = object()
    mock_ingest_main = MagicMock(return_value=expected_code)
    monkeypatch.setattr("src.evaluations.atant_to_taggraph.ingest_main", mock_ingest_main)

    result = main(["--help"])

    mock_ingest_main.assert_called_once_with(["--help"])
    assert result is expected_code
    assert capsys.readouterr().err.count("Warning:") == 1
