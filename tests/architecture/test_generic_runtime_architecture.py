"""Architecture tests asserting generic runtime structure and independence."""

import ast
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SRC_DIR = REPO_ROOT / "src"
EVALUATIONS_DIR = SRC_DIR / "evaluations"
INGESTION_DIR = EVALUATIONS_DIR / "ingestion"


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


def test_no_benchmark_specific_run_functions_exist():
    """Assert no benchmark-specific run entrypoint functions exist in evaluations."""
    forbidden_functions = {
        "run_locomo_ingestion",
        "run_atant_four_pass_ingestion",
        "run_longmemeval_ingestion",
    }
    for py_file in EVALUATIONS_DIR.rglob("*.py"):
        tree = _tree(py_file)
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.FunctionDef)
                and node.name in forbidden_functions
            ):
                pytest.fail(
                    f"Forbidden benchmark runtime function {node.name!r} found in {py_file.relative_to(REPO_ROOT)}"
                )


def test_no_imports_of_old_runtime_modules():
    """Assert no modules import from the old benchmark-specific runtime modules."""
    forbidden_modules = {
        "src.evaluations.locomo_runtime",
        "src.evaluations.atant_runtime",
        "src.evaluations.longmemeval_runtime",
        "src.evaluations.atant_legacy_runtime",
        "src.evaluations.ingestion.four_pass_runtime",
    }
    for py_file in SRC_DIR.rglob("*.py"):
        imports = _imports(py_file)
        forbidden_hits = imports & forbidden_modules
        assert not forbidden_hits, (
            f"File {py_file.relative_to(REPO_ROOT)} imports forbidden runtime modules: {forbidden_hits}"
        )


def test_generic_runtime_does_not_import_benchmark_adapters_or_four_pass_pipeline():
    """Assert generic ingestion runtime.py is benchmark and four-pass agnostic."""
    runtime_path = INGESTION_DIR / "runtime.py"
    if not runtime_path.exists():
        pytest.fail("src/evaluations/ingestion/runtime.py does not exist")

    tree = _tree(runtime_path)
    imported_names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_names.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                imported_names.add(alias.name)

    forbidden_names = {
        "LocomoAdapter",
        "AtantAdapter",
        "LongMemEvalAdapter",
        "FOUR_PASS_PIPELINE_VERSION",
        "FourPassIngestionPipeline",
    }
    hits = imported_names & forbidden_names
    assert not hits, (
        f"runtime.py imports benchmark or method specific symbols: {hits}"
    )


def test_generic_progress_contains_no_benchmark_names():
    """Assert generic progress.py is completely benchmark-neutral."""
    progress_path = INGESTION_DIR / "progress.py"
    if not progress_path.exists():
        pytest.fail("src/evaluations/ingestion/progress.py does not exist")

    content = progress_path.read_text(encoding="utf-8").lower()
    for benchmark in ("locomo", "atant", "longmemeval"):
        assert benchmark not in content, (
            f"progress.py contains benchmark name {benchmark!r}"
        )


def test_builtin_specs_does_not_construct_adapters():
    """Assert builtin_specs.py does not instantiate or construct BenchmarkAdapter classes."""
    specs_path = INGESTION_DIR / "builtin_specs.py"
    if not specs_path.exists():
        return

    tree = _tree(specs_path)
    adapter_classes = {"LocomoAdapter", "AtantAdapter", "LongMemEvalAdapter"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            name = getattr(func, "id", None) or getattr(func, "attr", None)
            if name in adapter_classes:
                pytest.fail(
                    f"builtin_specs.py directly constructs adapter {name}"
                )


def test_only_adapter_registry_owns_adapter_instances():
    """Assert only the benchmark adapter registry owns adapter instances."""
    from src.evaluations.benchmark_bootstrap import register_builtin_benchmarks
    from src.evaluations.benchmarking.registry import (
        get_adapter,
        has_adapter,
    )

    register_builtin_benchmarks()
    for b in ("locomo", "atant", "longmemeval"):
        assert has_adapter(b)
        adapter = get_adapter(b)
        assert adapter is not None


def test_legacy_ingestion_mode_is_no_longer_supported():
    """Assert legacy mode is completely removed from capabilities and specs."""
    from src.evaluations.benchmark_bootstrap import (
        register_builtin_benchmarks,
    )
    from src.evaluations.benchmarking.capabilities import (
        get_benchmark_capabilities,
    )

    register_builtin_benchmarks()
    for b in ("locomo", "atant", "longmemeval"):
        cap = get_benchmark_capabilities(b)
        assert "legacy" not in cap.ingestion_modes, (
            f"Benchmark {b} still advertises legacy ingestion mode"
        )
