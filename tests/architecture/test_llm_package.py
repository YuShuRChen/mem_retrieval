import ast
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SRC_DIR = REPO_ROOT / "src"
LLM_DIR = SRC_DIR / "llm"
FACTORY_PATH = LLM_DIR / "factory.py"


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module)
    return imports


def test_generic_llm_factory_owns_client_construction():
    assert FACTORY_PATH.is_file()
    assert not (
        SRC_DIR / "evaluations" / "benchmarking" / "llm_factory.py"
    ).exists()


def test_llm_package_does_not_depend_on_evaluations():
    for path in LLM_DIR.rglob("*.py"):
        assert not any(
            imported.startswith("src.evaluations")
            for imported in _imports(path)
        ), f"{path.relative_to(REPO_ROOT)} depends on evaluations"


def test_workflow_runtimes_use_generic_factory():
    ingestion_runtime = (
        SRC_DIR / "evaluations" / "ingestion" / "runtime.py"
    ).read_text(encoding="utf-8")
    evaluation_cli = (
        SRC_DIR / "evaluations" / "evaluate_benchmark.py"
    ).read_text(encoding="utf-8")

    assert "from src.llm.factory import get_llm" in ingestion_runtime
    assert "from src.llm.factory import get_llm" in evaluation_cli


def test_provider_factory_is_not_duplicated_under_evaluations():
    for path in (SRC_DIR / "evaluations").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        definitions = {
            node.name
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        assert "get_llm" not in definitions, (
            f"{path.relative_to(REPO_ROOT)} duplicates generic provider construction"
        )
