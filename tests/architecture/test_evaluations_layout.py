import ast
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SRC_DIR = REPO_ROOT / "src"
EVALUATIONS_DIR = SRC_DIR / "evaluations"

EXPECTED_ROOT_MODULES = {
    "__init__.py",
    "atant_legacy_runtime.py",
    "atant_runtime.py",
    "atant_to_taggraph.py",
    "benchmark_bootstrap.py",
    "cli_contracts.py",
    "evaluate_benchmark.py",
    "ingest_benchmark.py",
    "ingestion_canonical_reuse_quality.py",
    "ingestion_quality.py",
    "ingestion_retrieval_attribution.py",
    "locomo_runtime.py",
    "longmemeval_runtime.py",
    "longmemeval_to_taggraph.py",
    "offline_eval.py",
}


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module)
    return imports


def test_evaluations_root_contains_only_allowlisted_modules():
    assert {
        path.name for path in EVALUATIONS_DIR.glob("*.py")
    } == EXPECTED_ROOT_MODULES


def test_generated_results_and_converter_utilities_are_outside_src():
    assert not (EVALUATIONS_DIR / "results").exists()
    assert not (EVALUATIONS_DIR / "longmemeval_to_md.py").exists()
    assert not (EVALUATIONS_DIR / "longmemeval_loader.py").exists()
    assert (
        REPO_ROOT / "tools" / "longmemeval" / "export_markdown.py"
    ).is_file()
    assert (
        REPO_ROOT / "tools" / "longmemeval" / "raw_loader.py"
    ).is_file()


def test_no_generated_csv_artifacts_live_under_src():
    assert not list(SRC_DIR.rglob("*.csv"))


def test_llm_and_methods_do_not_import_evaluation_orchestration():
    for path in (SRC_DIR / "llm").rglob("*.py"):
        assert not any(
            imported.startswith("src.evaluations")
            for imported in _imports(path)
        )
    for path in (SRC_DIR / "methods").rglob("*.py"):
        assert not any(
            imported.startswith(
                (
                    "src.evaluations.ingestion",
                    "src.evaluations.evaluation",
                )
            )
            for imported in _imports(path)
        )
