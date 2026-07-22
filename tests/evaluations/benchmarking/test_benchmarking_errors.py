import unittest
import ast
from pathlib import Path

from src.evaluations.benchmarking.errors import (
    BenchmarkingError,
    BenchmarkAdapterError,
    BenchmarkDataError,
    UnsupportedBenchmarkOperation,
    DuplicateBenchmarkAdapterError,
    UnknownBenchmarkAdapterError,
)

class TestBenchmarkingErrors(unittest.TestCase):
    def test_error_hierarchy_and_messages(self):
        # Verify base types
        self.assertTrue(issubclass(BenchmarkAdapterError, BenchmarkingError))
        self.assertTrue(issubclass(BenchmarkDataError, BenchmarkAdapterError))
        self.assertTrue(issubclass(UnsupportedBenchmarkOperation, BenchmarkAdapterError))
        self.assertTrue(issubclass(DuplicateBenchmarkAdapterError, BenchmarkingError))
        self.assertTrue(issubclass(UnknownBenchmarkAdapterError, BenchmarkingError))

        # Verify messages work
        e = BenchmarkDataError("parsing failed")
        self.assertEqual(str(e), "parsing failed")

        e2 = UnsupportedBenchmarkOperation("unsupported")
        self.assertEqual(str(e2), "unsupported")

    def test_errors_dependency_boundaries(self):
        errors_file = Path(__file__).resolve().parent.parent.parent.parent / "src/evaluations/benchmarking/errors.py"
        self.assertTrue(errors_file.exists())
        
        with open(errors_file, "r", encoding="utf-8") as f:
            tree = ast.parse(f.read())
            
        # Confirm no concrete imports or other project imports
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertFalse(alias.name.startswith("src."))
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    self.assertFalse(node.module.startswith("src."))
