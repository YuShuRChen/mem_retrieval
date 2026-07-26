import ast
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EVALUATIONS_DIR = REPO_ROOT / "src" / "evaluations"
INGESTION_DIR = EVALUATIONS_DIR / "ingestion"
ACTIVE_RUNTIMES = (
    EVALUATIONS_DIR / "longmemeval_runtime.py",
    EVALUATIONS_DIR / "atant_runtime.py",
    EVALUATIONS_DIR / "locomo_runtime.py",
)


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


def test_shared_runtime_owns_active_executor_construction():
    shared = INGESTION_DIR / "concurrent_runtime.py"
    assert "concurrent.futures" in _imports(shared)

    for runtime in ACTIVE_RUNTIMES:
        assert "concurrent.futures" not in _imports(runtime)
        assert "ThreadPoolExecutor" not in runtime.read_text(encoding="utf-8")


def test_whole_run_fatal_exception_has_one_definition():
    definitions = []
    for path in EVALUATIONS_DIR.rglob("*.py"):
        for node in ast.walk(_tree(path)):
            if isinstance(node, ast.ClassDef) and node.name == "FatalIngestionRunError":
                definitions.append(path.relative_to(REPO_ROOT))

    assert definitions == [
        Path("src/evaluations/ingestion/errors.py"),
    ]


def test_shared_runtime_is_benchmark_neutral():
    imports = _imports(INGESTION_DIR / "concurrent_runtime.py")
    forbidden = (
        "src.evaluations.benchmarks",
        "src.evaluations.longmemeval_runtime",
        "src.evaluations.atant_runtime",
        "src.evaluations.locomo_runtime",
    )
    assert not any(
        imported.startswith(forbidden)
        for imported in imports
    )


def test_active_runtimes_depend_on_shared_runtime():
    for runtime in ACTIVE_RUNTIMES:
        source = runtime.read_text(encoding="utf-8")
        assert "src.evaluations.ingestion.concurrent_runtime" in _imports(runtime)
        assert (
            "fail_fast=False" in source
            or '"fail_fast": False' in source
        )
        assert (
            "is_fatal_exception=is_fatal_ingestion_exception" in source
            or (
                '"is_fatal_exception": '
                "is_fatal_ingestion_exception"
            ) in source
        )


def test_active_four_pass_runtimes_do_not_import_atant_legacy():
    for runtime in ACTIVE_RUNTIMES:
        assert not any(
            imported.startswith("src.evaluations.atant_legacy_runtime")
            for imported in _imports(runtime)
        )


def test_worker_llm_clients_are_owned_by_shared_ingestion_runtime():
    runtime_imports = _imports(INGESTION_DIR / "runtime.py")
    assert "src.evaluations.ingestion.llm_clients" in runtime_imports

    for runtime in ACTIVE_RUNTIMES:
        assert "src.evaluations.ingestion.llm_clients" not in _imports(runtime)

    methods_dir = REPO_ROOT / "src" / "methods" / "tag_graph" / "ingestion"
    for path in methods_dir.rglob("*.py"):
        assert "src.evaluations.ingestion.llm_clients" not in _imports(path)


def test_credentials_do_not_enter_ingestion_identity_modules():
    identity_modules = (
        INGESTION_DIR / "cache.py",
        INGESTION_DIR / "manifest.py",
        EVALUATIONS_DIR / "benchmarking" / "note_identity.py",
    )
    forbidden_names = (
        "options.api_keys",
        "runtime_options",
        "create_llm_for_worker",
        "WorkerLLMClients",
    )
    for path in identity_modules:
        source = path.read_text(encoding="utf-8")
        assert not any(name in source for name in forbidden_names)

    note_imports = _imports(
        EVALUATIONS_DIR / "benchmarking" / "note_identity.py"
    )
    assert "src.evaluations.cli_contracts" not in note_imports
    assert "src.evaluations.ingestion.llm_clients" not in note_imports


def test_worker_to_auth_slot_mapping_has_one_owner():
    mapping_expression = "worker_id // self._workers_per_key"
    owners = []
    for path in EVALUATIONS_DIR.rglob("*.py"):
        if mapping_expression in path.read_text(encoding="utf-8"):
            owners.append(path.relative_to(EVALUATIONS_DIR).as_posix())

    assert owners == ["ingestion/llm_clients.py"]
