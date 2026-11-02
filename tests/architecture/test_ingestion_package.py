import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SRC_DIR = REPO_ROOT / "src"


def test_canonical_ingestion_imports_work_in_fresh_interpreter():
    code = """
from src.ingestion.runtime import run_ingestion
from src.ingestion.registry import IngestionMethodRegistry
from src.methods.tag_graph.ingestion.runtime import FourPassCaseRunner
from src.methods.tag_graph.ingestion.pipeline_factory import create_case_ingestion_pipeline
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
        "concurrent_runtime.py",
        "contracts.py",
        "deferred_runtime.py",
        "errors.py",
        "failure_reporting.py",
        "llm_clients.py",
        "manifest.py",
        "output.py",
            "progress.py",
            "request_limiter.py",
            "registry.py",
        "results.py",
        "source_artifacts.py",
        "retry.py",
        "runtime.py",
        "terminal_output.py",
        "work_plan.py",
    }
    ingestion_dir = SRC_DIR / "ingestion"
    method_dir = SRC_DIR / "methods" / "tag_graph" / "ingestion"

    assert expected_modules == {path.name for path in ingestion_dir.glob("*.py")}
    assert (method_dir / "metrics.py").is_file()
    assert (method_dir / "method.py").is_file()
    assert (SRC_DIR / "benchmarks" / "note_identity.py").is_file()
    assert not list((SRC_DIR / "evaluations" / "ingestion").rglob("*.py"))
    for runtime_name in (
        "longmemeval_runtime.py",
        "atant_runtime.py",
        "atant_legacy_runtime.py",
        "locomo_runtime.py",
    ):
        assert not (SRC_DIR / "evaluations" / runtime_name).exists()
