import ast
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent.parent
BENCHMARKING_DIR = REPO_ROOT / "src" / "benchmarks"

EXPECTED_MODULES = {
    "__init__.py",
    "adapter.py",
    "atant.py",
    "bootstrap.py",
    "capabilities.py",
    "contracts.py",
    "errors.py",
    "ingestion_builtins.py",
    "ingestion_profiles.py",
    "ingestion_registry.py",
    "ingestion_rendering.py",
    "locomo.py",
    "locomo_rendering.py",
    "longmemeval.py",
    "note_identity.py",
    "registry.py",
    "selection.py",
}


def _tree(path: Path) -> ast.AST:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _imports(path: Path) -> set[str]:
    imports: set[str] = set()
    for node in ast.walk(_tree(path)):
        if isinstance(node, ast.Import):
            imports.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module)
    return imports


def test_benchmarking_contains_only_shared_modules():
    assert {path.name for path in BENCHMARKING_DIR.glob("*.py")} == EXPECTED_MODULES


def test_benchmarking_defines_no_workflow_orchestration():
    forbidden_definitions = {
        "BenchmarkIngestionRunner",
        "BenchmarkEvaluationRunner",
        "create_retriever_factory",
        "create_case_ingestion_pipeline",
        "CasePromptCache",
    }
    for path in BENCHMARKING_DIR.glob("*.py"):
        defined = {
            node.name
            for node in ast.walk(_tree(path))
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        }
        assert not defined & forbidden_definitions, (
            f"{path.relative_to(REPO_ROOT)} defines workflow orchestration "
            f"{sorted(defined & forbidden_definitions)}"
        )


def test_benchmarking_has_no_method_specific_dependencies():
    forbidden_prefixes = (
        "src.methods.tag_graph.ingestion",
        "src.methods.adaptive_graph",
    )
    for path in BENCHMARKING_DIR.glob("*.py"):
        for imported in _imports(path):
            assert not imported.startswith(forbidden_prefixes), (
                f"{path.relative_to(REPO_ROOT)} imports method-specific module "
                f"{imported!r}"
            )


def test_note_identity_is_workflow_neutral():
    path = BENCHMARKING_DIR / "note_identity.py"
    imports = _imports(path)

    assert not any(
        imported.startswith(
            (
                "src.evaluations.ingestion",
                "src.evaluations.evaluation",
            )
        )
        for imported in imports
    )


def test_contracts_do_not_depend_on_concrete_adapters():
    imports = _imports(BENCHMARKING_DIR / "contracts.py")
    assert not any(
        imported.startswith("src.benchmarks")
        for imported in imports
    )


def test_capabilities_are_separate_from_evaluation_profiles():
    profile_source = (BENCHMARKING_DIR / "ingestion_profiles.py").read_text(
        encoding="utf-8"
    )
    for capability_field in (
        "ingestion_modes",
        "supports_production_ingestion",
        "supports_retrieval_evaluation",
        "supports_answer_evaluation",
    ):
        assert capability_field not in profile_source
