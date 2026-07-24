import ast
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EVALUATIONS_DIR = REPO_ROOT / "src" / "evaluations"
WRAPPERS = {
    "offline_eval.py": "src.evaluations.evaluate_benchmark",
    "atant_to_taggraph.py": "src.evaluations.ingest_benchmark",
    "longmemeval_to_taggraph.py": "src.evaluations.ingest_benchmark",
}


def _tree(path: Path) -> ast.AST:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _imports(path: Path) -> set[str]:
    imports = set()
    for node in ast.walk(_tree(path)):
        if isinstance(node, ast.Import):
            imports.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module)
    return imports


def test_deprecated_clis_delegate_and_warn_visibly():
    allowed_functions = {
        "offline_eval.py": {"translate_offline_eval_args", "main"},
        "atant_to_taggraph.py": {"translate_atant_args", "main"},
        "longmemeval_to_taggraph.py": {
            "translate_longmemeval_args",
            "main",
        },
    }
    for filename, canonical_module in WRAPPERS.items():
        path = EVALUATIONS_DIR / filename
        source = path.read_text(encoding="utf-8")
        functions = {
            node.name
            for node in _tree(path).body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        assert functions == allowed_functions[filename]
        assert canonical_module in _imports(path)
        assert "Warning: src.evaluations." in source
        assert "warnings.warn" not in source


def test_old_internal_module_files_remain_absent():
    obsolete = (
        EVALUATIONS_DIR / "evaluation_runtime.py",
        EVALUATIONS_DIR / "ingestion_runtime.py",
        EVALUATIONS_DIR / "ingestion_cache.py",
        EVALUATIONS_DIR / "benchmarking" / "ingestion_runner.py",
        EVALUATIONS_DIR / "benchmarking" / "evaluation_runner.py",
    )
    assert not any(path.exists() for path in obsolete)


def test_benchmarking_workflow_exports_document_canonical_destinations():
    source = (EVALUATIONS_DIR / "benchmarking" / "__init__.py").read_text(
        encoding="utf-8"
    )
    assert "def __getattr__" in source
    assert source.count("# Deprecated compatibility export") >= 3
    assert (
        "Canonical: src.evaluations.ingestion.runner.BenchmarkIngestionRunner"
        in source
    )
    assert (
        "Canonical: src.evaluations.evaluation.runner.BenchmarkEvaluationRunner"
        in source
    )


def test_profile_compatibility_name_is_a_direct_alias():
    path = EVALUATIONS_DIR / "benchmarking" / "evaluation_profiles.py"
    aliases = {
        node.targets[0].id: node.value.id
        for node in _tree(path).body
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and isinstance(node.value, ast.Name)
    }
    assert aliases["BenchmarkEvaluationProfile"] == "EvaluationProfile"


def test_atant_legacy_is_registered_only_for_atant():
    path = EVALUATIONS_DIR / "ingestion" / "builtin_specs.py"
    source = path.read_text(encoding="utf-8")
    assert source.count('"legacy": _run_atant_legacy') == 1
    for runtime in (
        "longmemeval_runtime.py",
        "atant_runtime.py",
        "locomo_runtime.py",
    ):
        assert "atant_legacy_runtime" not in (
            EVALUATIONS_DIR / runtime
        ).read_text(encoding="utf-8")
