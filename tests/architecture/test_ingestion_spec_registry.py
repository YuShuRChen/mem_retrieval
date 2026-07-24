import ast
from pathlib import Path

from src.evaluations.benchmark_bootstrap import register_builtin_benchmarks
from src.evaluations.benchmarking.capabilities import get_benchmark_capabilities
from src.evaluations.ingestion.spec_registry import get_ingestion_spec


REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EVALUATIONS_DIR = REPO_ROOT / "src" / "evaluations"
INGESTION_DIR = EVALUATIONS_DIR / "ingestion"
CONCRETE_RUNTIME_MODULES = {
    "src.evaluations.longmemeval_runtime",
    "src.evaluations.atant_runtime",
    "src.evaluations.atant_legacy_runtime",
    "src.evaluations.locomo_runtime",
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


def test_generic_dispatch_and_registry_do_not_import_concrete_runtimes():
    for name in ("runtime.py", "spec_registry.py", "specs.py"):
        assert not (_imports(INGESTION_DIR / name) & CONCRETE_RUNTIME_MODULES)


def test_builtin_specs_is_the_concrete_runtime_registration_layer():
    assert (
        _imports(INGESTION_DIR / "builtin_specs.py")
        & CONCRETE_RUNTIME_MODULES
    ) == CONCRETE_RUNTIME_MODULES

    for path in INGESTION_DIR.glob("*.py"):
        if path.name == "builtin_specs.py":
            continue
        assert not (_imports(path) & CONCRETE_RUNTIME_MODULES)


def test_benchmark_adapters_do_not_import_ingestion_or_runtimes():
    for path in (EVALUATIONS_DIR / "benchmarks").glob("*.py"):
        imports = _imports(path)
        assert not any(
            imported.startswith("src.evaluations.ingestion")
            or imported in CONCRETE_RUNTIME_MODULES
            for imported in imports
        )


def test_runtime_contains_no_benchmark_name_dispatch():
    tree = _tree(INGESTION_DIR / "runtime.py")
    benchmark_names = {"longmemeval", "atant", "locomo"}
    compared_literals = {
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and node.value.lower() in benchmark_names
    }
    assert not compared_literals


def test_registered_modes_match_benchmark_capabilities():
    register_builtin_benchmarks()

    for benchmark in ("longmemeval", "atant", "locomo"):
        capabilities = get_benchmark_capabilities(benchmark)
        spec = get_ingestion_spec(benchmark)
        assert set(spec.runtimes_by_mode) == set(capabilities.ingestion_modes)
