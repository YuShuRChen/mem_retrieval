import unittest
import ast
from pathlib import Path


class TestEvaluationDependencies(unittest.TestCase):
    def setUp(self):
        self.repo_root = Path(__file__).resolve().parent.parent.parent
        self.src_dir = self.repo_root / "src"
        assert self.src_dir.is_dir(), f"Source directory not found: {self.src_dir}"
        assert list(self.src_dir.rglob("*.py")), "No python files found in source directory"

    def _get_imports_of_file(self, path: Path) -> list[str]:
        content = path.read_text(encoding="utf-8")
        try:
            tree = ast.parse(content, filename=str(path))
        except SyntaxError:
            return []
        
        imports = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for name in node.names:
                    imports.append(name.name)
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    imports.append(node.module)
                    # Also resolve relative imports
                    if node.level > 0:
                        parts = path.parts
                        # relative module path resolution
                        src_idx = parts.index("src")
                        rel_parts = parts[src_idx:-1]
                        if node.level > 1:
                            rel_parts = rel_parts[:-node.level+1]
                        module_prefix = ".".join(rel_parts)
                        imports.append(f"{module_prefix}.{node.module}")
        return imports

    def test_evaluations_dependency_boundaries(self):
        for p in self.src_dir.glob("**/*.py"):
            rel_path = p.relative_to(self.src_dir)
            parts = rel_path.parts
            
            # Skip dunder files
            if p.name.startswith("__"):
                continue

            imports = self._get_imports_of_file(p)

            # Rule 1: benchmark adapters (src/evaluations/benchmarks/*) must not import runners
            if len(parts) >= 2 and parts[0] == "evaluations" and parts[1] == "benchmarks":
                for imp in imports:
                    if "evaluations.ingestion.runner" in imp or "evaluations.evaluation.runner" in imp:
                        self.fail(f"Dependency violation in {rel_path}: Benchmark adapters must not import runners (found '{imp}')")

            # Rule 2: benchmark-neutral runners (src/evaluations/benchmarking/*) must not import concrete benchmarks
            if len(parts) >= 2 and parts[0] == "evaluations" and parts[1] == "benchmarking":
                for imp in imports:
                    if "evaluations.benchmarks." in imp:
                        self.fail(f"Dependency violation in {rel_path}: Benchmark-neutral runners must not import concrete benchmarks (found '{imp}')")

            # Rule 3: LLM layer (src/llm/*) must not import evaluations or TagGraph methods
            if len(parts) >= 1 and parts[0] == "llm":
                for imp in imports:
                    if "evaluations" in imp or "methods.tag_graph" in imp:
                        self.fail(f"Dependency violation in {rel_path}: LLM layer must not import evaluations or TagGraph (found '{imp}')")

            # Rule 4: TagGraph ingestion (src/methods/tag_graph/ingestion/*) must not import benchmark adapters or runners
            if len(parts) >= 4 and parts[0] == "methods" and parts[1] == "tag_graph" and parts[2] == "ingestion":
                for imp in imports:
                    if "evaluations.benchmarks" in imp or "evaluations.benchmarking" in imp:
                        self.fail(f"Dependency violation in {rel_path}: TagGraph Ingestion must not import benchmark adapters/runners (found '{imp}')")

    def test_no_local_retry_sleeps(self):
        # Allow sleeps only through injected/shared retry implementations.
        allowed_sleep_paths = {
            Path("evaluations/ingestion/retry.py"),
            Path("evaluations/ingestion/deferred_runtime.py"),
            Path("evaluations/atant_legacy_runtime.py"),
            Path("evaluations/longmemeval_to_taggraph.py"),
        }
        for p in self.src_dir.glob("evaluations/**/*.py"):
            if p.relative_to(self.src_dir) in allowed_sleep_paths or p.name.startswith("__"):
                continue
            content = p.read_text(encoding="utf-8")
            if "time.sleep" in content:
                self.fail(f"Forbidden local sleep found in {p.relative_to(self.src_dir)}. Sleeps must go through injected/shared retry implementations.")
