import pytest
import sys
from pathlib import Path

from src.evaluations.evaluate_benchmark import parse_evaluation_args, run_evaluation, main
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
