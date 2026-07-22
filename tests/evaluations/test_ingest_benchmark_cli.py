import pytest
from pathlib import Path

from src.evaluations.ingest_benchmark import parse_ingestion_args, run_ingestion, main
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
