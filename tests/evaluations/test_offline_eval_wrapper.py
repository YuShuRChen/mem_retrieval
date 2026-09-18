from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.evaluations.offline_eval import main, translate_offline_eval_args


def test_translate_offline_eval_args_defaults():
    args = translate_offline_eval_args([])
    assert "--benchmark" in args
    idx_bm = args.index("--benchmark")
    assert args[idx_bm + 1] == "longmemeval"

    idx_out = args.index("--output")
    assert args[idx_out + 1] == (
        "artifacts/evaluation_results/raw/"
        "offline_eval_tag_graph_tfidf_gemini-3.5-flash.csv"
    )
    idx_preextracted = args.index("--preextracted-dir")
    assert args[idx_preextracted + 1] == (
        "data/four_pass_ingestion/longmemeval/longmemeval_s_cleaned/"
        "tag_graph/gemini/gemini-3.5-flash"
    )


def test_translate_offline_eval_args_explicit_output():
    raw_args = [
        "--dataset", "/path/to/ds.json",
        "--preextracted-dir", "/path/to/extracted",
        "--output", "/custom/output.csv",
        "--method", "adaptive_graph",
        "--limit", "10",
        "--split", "test",
        "--model", "gpt-4o",
    ]
    args = translate_offline_eval_args(raw_args)

    assert args[args.index("--output") + 1] == "/custom/output.csv"
    assert args[args.index("--method") + 1] == "adaptive_graph"
    assert args[args.index("--limit") + 1] == "10"
    assert args[args.index("--split") + 1] == "test"
    assert args[args.index("--model") + 1] == "gpt-4o"


def test_offline_eval_main_delegates(monkeypatch, capsys):
    expected_code = object()
    mock_evaluate_main = MagicMock(return_value=expected_code)
    monkeypatch.setattr("src.evaluations.offline_eval.evaluate_main", mock_evaluate_main)

    result = main(["--limit", "5"])

    assert mock_evaluate_main.call_count == 1
    passed_args = mock_evaluate_main.call_args[0][0]
    assert "--limit" in passed_args
    assert passed_args[passed_args.index("--limit") + 1] == "5"

    captured = capsys.readouterr()
    assert result is expected_code
    assert captured.err.count("Warning:") == 1
    assert "src.evaluations.offline_eval is deprecated" in captured.err


def test_offline_eval_forwards_help(monkeypatch, capsys):
    expected_code = object()
    mock_evaluate_main = MagicMock(return_value=expected_code)
    monkeypatch.setattr("src.evaluations.offline_eval.evaluate_main", mock_evaluate_main)

    result = main(["--help"])

    mock_evaluate_main.assert_called_once_with(["--help"])
    assert result is expected_code
    assert capsys.readouterr().err.count("Warning:") == 1
