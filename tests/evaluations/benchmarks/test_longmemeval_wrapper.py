from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.evaluations.longmemeval_to_taggraph import main, translate_longmemeval_args


def test_translate_longmemeval_args_defaults():
    raw_args = ["--provider", "openai"]
    args = translate_longmemeval_args(raw_args)

    assert args[args.index("--benchmark") + 1] == "longmemeval"
    assert args[args.index("--provider") + 1] == "openai"
    assert args[args.index("--ingestion-mode") + 1] == "four-pass"
    assert (
        "data/four_pass_ingestion/longmemeval/"
        "longmemeval_s_cleaned/tag_graph/openai"
        in args[args.index("--output-root") + 1]
    )


def test_translate_longmemeval_args_slicing_and_cache():
    raw_args = [
        "--provider", "openai",
        "--model", "gpt-4o",
        "--dataset", "benchmark/longmemeval/longmemeval_s_cleaned.json",
        "--split", "default",
        "--start-index", "2",
        "--end-index", "10",
        "--limit", "5",
        "--workers", "4",
        "--no-cache",
        "--rendering-mode", "speaker_caption",
    ]
    args = translate_longmemeval_args(raw_args)

    assert args[args.index("--start-index") + 1] == "2"
    assert args[args.index("--end-index") + 1] == "10"
    assert args[args.index("--limit") + 1] == "5"
    assert args[args.index("--workers") + 1] == "4"
    assert "--no-cache" in args
    assert args[args.index("--rendering-mode") + 1] == "speaker_caption"


def test_longmemeval_wrapper_forwards_repeated_api_keys():
    args = translate_longmemeval_args([
        "--provider", "openai",
        "--api-key", "KEY_A",
        "--api-key", "KEY_B",
    ])

    assert [
        args[index + 1]
        for index, value in enumerate(args)
        if value == "--api-key"
    ] == ["KEY_A", "KEY_B"]


def test_longmemeval_wrapper_main_delegates(monkeypatch, capsys):
    expected_code = object()
    mock_ingest_main = MagicMock(return_value=expected_code)
    monkeypatch.setattr("src.evaluations.longmemeval_to_taggraph.ingest_main", mock_ingest_main)

    result = main(["--provider", "openai", "--limit", "2"])

    assert mock_ingest_main.call_count == 1
    passed_args = mock_ingest_main.call_args[0][0]
    assert "--benchmark" in passed_args
    assert passed_args[passed_args.index("--benchmark") + 1] == "longmemeval"
    assert passed_args[passed_args.index("--limit") + 1] == "2"

    captured = capsys.readouterr()
    assert result is expected_code
    assert captured.err.count("Warning:") == 1
    assert (
        "src.evaluations.longmemeval_to_taggraph is deprecated"
        in captured.err
    )


def test_longmemeval_wrapper_forwards_help(monkeypatch, capsys):
    expected_code = object()
    mock_ingest_main = MagicMock(return_value=expected_code)
    monkeypatch.setattr("src.evaluations.longmemeval_to_taggraph.ingest_main", mock_ingest_main)

    result = main(["--help"])

    mock_ingest_main.assert_called_once_with(["--help"])
    assert result is expected_code
    assert capsys.readouterr().err.count("Warning:") == 1
