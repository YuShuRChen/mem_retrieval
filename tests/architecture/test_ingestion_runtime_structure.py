import ast
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EVALUATIONS_DIR = REPO_ROOT / "src" / "evaluations"
SRC_DIR = REPO_ROOT / "src"
INGESTION_DIR = SRC_DIR / "ingestion"
GENERIC_RUNTIME = INGESTION_DIR / "runtime.py"
DEPRECATED_RUNTIMES = (
    EVALUATIONS_DIR / "longmemeval_runtime.py",
    EVALUATIONS_DIR / "atant_runtime.py",
    EVALUATIONS_DIR / "locomo_runtime.py",
    EVALUATIONS_DIR / "atant_legacy_runtime.py",
    EVALUATIONS_DIR / "ingestion" / "four_pass_runtime.py",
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

    for deprecated in DEPRECATED_RUNTIMES:
        assert not deprecated.exists()
    assert "concurrent.futures" not in _imports(GENERIC_RUNTIME)


def test_whole_run_fatal_exception_has_one_definition():
    definitions = []
    for path in SRC_DIR.rglob("*.py"):
        for node in ast.walk(_tree(path)):
            if isinstance(node, ast.ClassDef) and node.name == "FatalIngestionRunError":
                definitions.append(path.relative_to(REPO_ROOT))

    assert definitions == [
        Path("src/ingestion/errors.py"),
    ]


def test_shared_runtime_is_benchmark_neutral():
    imports = _imports(INGESTION_DIR / "concurrent_runtime.py")
    forbidden = (
        "src.benchmarks",
        "src.evaluations.longmemeval_runtime",
        "src.evaluations.atant_runtime",
        "src.evaluations.locomo_runtime",
    )
    assert not any(
        imported.startswith(forbidden)
        for imported in imports
    )


def test_active_runtimes_depend_on_shared_runtime():
    source = GENERIC_RUNTIME.read_text(encoding="utf-8")
    assert "src.ingestion.concurrent_runtime" in _imports(GENERIC_RUNTIME)
    assert (
        "fail_fast=False" in source
        or '"fail_fast": False' in source
    )
    assert '"is_fatal_exception": method_run.is_fatal_failure' in source


def test_active_four_pass_runtimes_do_not_import_atant_legacy():
    assert not any(
        imported.startswith("src.evaluations.atant_legacy_runtime")
        for imported in _imports(GENERIC_RUNTIME)
    )


def test_worker_llm_clients_are_owned_by_shared_ingestion_runtime():
    command = SRC_DIR / "commands" / "ingest_benchmark.py"
    assert "src.ingestion.llm_clients" in _imports(command)

    methods_dir = REPO_ROOT / "src" / "methods" / "tag_graph" / "ingestion"
    for path in methods_dir.rglob("*.py"):
        assert "src.ingestion.llm_clients" not in _imports(path)


def test_credentials_do_not_enter_ingestion_identity_modules():
    identity_modules = (
        INGESTION_DIR / "manifest.py",
        SRC_DIR / "methods" / "tag_graph" / "ingestion" / "cache.py",
        SRC_DIR / "methods" / "tag_graph" / "ingestion" / "manifest.py",
        SRC_DIR / "benchmarks" / "note_identity.py",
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
        SRC_DIR / "benchmarks" / "note_identity.py"
    )
    assert "src.evaluations.cli_contracts" not in note_imports
    assert "src.ingestion.llm_clients" not in note_imports


def test_work_plan_requires_neutral_case_inputs():
    """Neutral work-plan construction must not duck-type benchmark-shaped inputs."""
    source = (INGESTION_DIR / "work_plan.py").read_text(encoding="utf-8")
    assert "getattr(" not in source
    assert ".interactions" not in source
    assert "interaction_id" not in source


def test_worker_to_auth_slot_mapping_has_one_owner():
    mapping_expression = "worker_id // self._workers_per_key"
    owners = []
    for path in SRC_DIR.rglob("*.py"):
        if mapping_expression in path.read_text(encoding="utf-8"):
            owners.append(path.relative_to(SRC_DIR).as_posix())

    assert owners == ["ingestion/llm_clients.py"]
