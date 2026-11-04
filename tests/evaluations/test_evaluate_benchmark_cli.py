import pytest
import sys
from pathlib import Path

from src.evaluations.evaluate_benchmark import (
    main,
    parse_evaluation_args,
    resolve_evaluation_api_key,
    run_evaluation,
)
from src.benchmarks.selection import CaseSelection
from src.evaluations.cli_contracts import EvaluationOptions


def test_evaluate_cli_parsing():
    args = [
        "--benchmark", "longmemeval",
        "--dataset", "dummy_dataset.json",
        "--preextracted-dir", "dummy_preextracted",
        "--output", "dummy_out.csv",
        "--method", "tag_graph",
        "--k", "3",
    ]
    parsed = parse_evaluation_args(args)
    assert parsed.benchmark == "longmemeval"
    assert parsed.dataset == "dummy_dataset.json"
    assert parsed.preextracted_dir == "dummy_preextracted"
    assert parsed.output == "dummy_out.csv"
    assert parsed.method == "tag_graph"
    assert parsed.k == 3


def test_evaluation_api_key_uses_first_numbered_key(tmp_path):
    dotenv = tmp_path / ".env"
    dotenv.write_text(
        "OPENAI_API_KEY_2=second\nOPENAI_API_KEY_1=first\n",
        encoding="utf-8",
    )

    assert resolve_evaluation_api_key(
        "openai",
        explicit=None,
        environ={},
        environment_file=dotenv,
    ) == "first"
    assert resolve_evaluation_api_key(
        "openai",
        explicit="explicit",
        environ={},
        environment_file=dotenv,
    ) == "explicit"


def test_evaluation_api_key_prefers_env_local_by_default(tmp_path, monkeypatch):
    env_local = tmp_path / ".env.local"
    dotenv = tmp_path / ".env"
    env_local.write_text("OPENAI_API_KEY=local\n", encoding="utf-8")
    dotenv.write_text("OPENAI_API_KEY=legacy\n", encoding="utf-8")
    monkeypatch.setattr(
        "src.evaluations.evaluate_benchmark.REPOSITORY_ROOT",
        tmp_path,
    )

    assert resolve_evaluation_api_key(
        "openai",
        explicit=None,
        environ={},
    ) == "local"


def test_evaluation_api_key_prefers_local_singular_over_legacy_numbered(
    tmp_path, monkeypatch
):
    (tmp_path / ".env.local").write_text(
        "OPENAI_API_KEY=local\n", encoding="utf-8"
    )
    (tmp_path / ".env").write_text(
        "OPENAI_API_KEY_1=legacy\n", encoding="utf-8"
    )
    monkeypatch.setattr(
        "src.evaluations.evaluate_benchmark.REPOSITORY_ROOT", tmp_path
    )

    assert resolve_evaluation_api_key(
        "openai", explicit=None, environ={}
    ) == "local"


def test_evaluate_cli_validation_errors(tmp_path):
    # Non-existent dataset
    args = [
        "--benchmark", "longmemeval",
        "--dataset", str(tmp_path / "missing.json"),
        "--preextracted-dir", str(tmp_path),
        "--output", str(tmp_path / "out.csv"),
        "--method", "tag_graph",
    ]
    with pytest.raises(SystemExit):
        main(args)

    # Non-existent pre-extracted dir
    args = [
        "--benchmark", "longmemeval",
        "--dataset", str(tmp_path), # path exists (as directory)
        "--preextracted-dir", str(tmp_path / "missing_dir"),
        "--output", str(tmp_path / "out.csv"),
        "--method", "tag_graph",
    ]
    # Make a dummy dataset file to pass first check
    dummy_dataset = tmp_path / "dummy.json"
    dummy_dataset.touch()
    args = [
        "--benchmark", "longmemeval",
        "--dataset", str(dummy_dataset),
        "--preextracted-dir", str(tmp_path / "missing_dir"),
        "--output", str(tmp_path / "out.csv"),
        "--method", "tag_graph",
    ]
    with pytest.raises(SystemExit):
        main(args)
