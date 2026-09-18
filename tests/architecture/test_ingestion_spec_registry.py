import ast
from pathlib import Path

from src.benchmarks.ingestion_builtins import (
    build_builtin_ingestion_profile_registry,
)
from src.ingestion.registry import IngestionMethodRegistry


REPO_ROOT = Path(__file__).resolve().parents[2]
INGESTION_DIR = REPO_ROOT / "src" / "ingestion"
TAG_GRAPH_INGESTION_DIR = (
    REPO_ROOT / "src" / "methods" / "tag_graph" / "ingestion"
)
EVALUATION_INGESTION_DIR = REPO_ROOT / "src" / "evaluations" / "ingestion"


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module)
    return imports


def test_neutral_ingestion_has_no_benchmark_evaluation_or_method_dependencies():
    for path in INGESTION_DIR.glob("*.py"):
        imports = _imports(path)
        assert not any(
            name.startswith("src.evaluations")
            or name.startswith("src.benchmarks")
            or name.startswith("src.methods")
            for name in imports
        ), path


def test_tag_graph_ingestion_has_no_benchmark_or_evaluation_dependencies():
    for path in TAG_GRAPH_INGESTION_DIR.glob("*.py"):
        imports = _imports(path)
        assert not any(
            name.startswith("src.evaluations")
            or name.startswith("src.benchmarks")
            for name in imports
        ), path


def test_registries_are_explicit_and_start_empty():
    assert IngestionMethodRegistry().available() == ()
    profiles = build_builtin_ingestion_profile_registry()
    assert profiles.available() == ("atant", "locomo", "longmemeval")


def test_evaluation_ingestion_package_is_removed():
    assert not list(EVALUATION_INGESTION_DIR.rglob("*.py"))
