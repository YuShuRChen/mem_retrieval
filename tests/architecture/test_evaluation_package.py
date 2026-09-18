import ast
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SRC_DIR = REPO_ROOT / "src"
EVALUATIONS_DIR = SRC_DIR / "evaluations"
EVALUATION_DIR = EVALUATIONS_DIR / "evaluation"


def _absolute_imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module)
    return imports


def test_canonical_evaluation_imports_work_in_both_package_orders():
    snippets = (
        """
import src.evaluations.benchmarking
import src.evaluations.evaluation
from src.evaluations.evaluation.runtime import evaluate_selected_cases
from src.evaluations.evaluation.runner import BenchmarkEvaluationRunner
from src.evaluations.evaluation.retriever_factory import create_retriever_factory
""",
        """
import src.evaluations.evaluation
import src.evaluations.benchmarking
from src.evaluations.evaluation.runtime import evaluate_selected_cases
from src.evaluations.evaluation.runner import BenchmarkEvaluationRunner
from src.evaluations.evaluation.retriever_factory import create_retriever_factory
""",
    )
    for code in snippets:
        subprocess.run(
            [sys.executable, "-c", code],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )


def test_evaluation_package_owns_evaluation_modules():
    expected_modules = {
        "__init__.py",
        "aggregation.py",
        "answer_generation.py",
        "answer_metrics.py",
        "note_index.py",
        "protocols.py",
        "provenance.py",
        "retrieval_metrics.py",
        "retriever_factory.py",
        "runner.py",
        "runtime.py",
        "serialization.py",
    }
    expected_retrievers = {
        "__init__.py",
        "adaptive_graph.py",
        "callable.py",
        "taggraph.py",
    }

    assert expected_modules <= {path.name for path in EVALUATION_DIR.glob("*.py")}
    assert expected_retrievers <= {
        path.name for path in (EVALUATION_DIR / "retrievers").glob("*.py")
    }
    assert (SRC_DIR / "benchmarks" / "note_identity.py").is_file()

    obsolete_paths = (
        EVALUATIONS_DIR / "evaluation_runtime.py",
        EVALUATIONS_DIR / "answer_generation.py",
        EVALUATIONS_DIR / "retriever_factory.py",
        EVALUATIONS_DIR / "benchmarking" / "evaluation_runner.py",
        EVALUATIONS_DIR / "benchmarking" / "evaluation_protocols.py",
    )
    assert not any(path.exists() for path in obsolete_paths)
    assert not list((EVALUATIONS_DIR / "retrievers").glob("*.py"))


def test_evaluation_does_not_depend_on_ingestion_execution():
    forbidden_prefixes = (
        "src.methods.tag_graph.ingestion.pipeline_factory",
        "src.methods.tag_graph.ingestion.runtime",
        "src.methods.tag_graph.ingestion.concepts",
        "src.methods.tag_graph.ingestion.mapping",
        "src.methods.tag_graph.ingestion.pipeline",
        "src.methods.tag_graph.ingestion.pruning",
        "src.methods.tag_graph.ingestion.stage_runner",
    )
    for path in EVALUATION_DIR.rglob("*.py"):
        for imported in _absolute_imports(path):
            assert not imported.startswith(forbidden_prefixes), (
                f"{path.relative_to(REPO_ROOT)} imports ingestion execution module "
                f"{imported!r}"
            )


def test_methods_do_not_depend_on_evaluation_package():
    for path in (SRC_DIR / "methods").rglob("*.py"):
        for imported in _absolute_imports(path):
            assert not imported.startswith("src.evaluations.evaluation"), (
                f"{path.relative_to(REPO_ROOT)} imports evaluation module {imported!r}"
            )
