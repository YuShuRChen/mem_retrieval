import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EVALUATIONS_DIR = REPO_ROOT / "src" / "evaluations"


def test_canonical_ingestion_imports_work_in_fresh_interpreter():
    code = """
from src.evaluations.ingestion.runtime import ingest_benchmark
from src.evaluations.ingestion.runner import BenchmarkIngestionRunner
from src.evaluations.ingestion.pipeline_factory import create_case_ingestion_pipeline
"""
    subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )


def test_obsolete_ingestion_import_paths_are_absent():
    obsolete_imports = (
        "evaluations.ingestion_runtime",
        "evaluations.ingestion_cache",
        "evaluations.ingestion_artifacts",
        "evaluations.taggraph_pipeline_factory",
        "evaluations.benchmarking.ingestion_runner",
        "evaluations.benchmarking.ingestion_protocols",
        "evaluations.benchmarking.interaction_rendering",
        "evaluations.benchmarking.locomo_rendering",
        "evaluations.benchmarking.ingestion_formatting",
        "evaluations.benchmarking.taggraph_store",
        "evaluations.benchmarking.case_retry",
        "evaluations.benchmarking.manifest",
        "evaluations.benchmarking.diagnostics",
        "evaluations.benchmarking.metrics_aggregation",
    )
    for path in (REPO_ROOT / "src").rglob("*.py"):
        content = path.read_text(encoding="utf-8")
        for obsolete_import in obsolete_imports:
            assert obsolete_import not in content, (
                f"Obsolete ingestion import {obsolete_import!r} found in "
                f"{path.relative_to(REPO_ROOT)}"
            )


def test_ingestion_package_owns_shared_ingestion_modules():
    expected_modules = {
        "__init__.py",
        "artifacts.py",
        "builtin_specs.py",
        "cache.py",
        "concurrent_runtime.py",
        "diagnostics.py",
        "errors.py",
        "formatting.py",
        "locomo_rendering.py",
        "manifest.py",
        "metrics.py",
        "pipeline_factory.py",
        "protocols.py",
        "rendering.py",
        "retry.py",
        "runner.py",
        "runtime.py",
        "spec_registry.py",
        "specs.py",
        "taggraph_store.py",
    }
    ingestion_dir = EVALUATIONS_DIR / "ingestion"

    assert expected_modules <= {path.name for path in ingestion_dir.glob("*.py")}
    assert (EVALUATIONS_DIR / "benchmarking" / "note_identity.py").is_file()
    for runtime_name in (
        "longmemeval_runtime.py",
        "atant_runtime.py",
        "atant_legacy_runtime.py",
        "locomo_runtime.py",
    ):
        assert (EVALUATIONS_DIR / runtime_name).is_file()
