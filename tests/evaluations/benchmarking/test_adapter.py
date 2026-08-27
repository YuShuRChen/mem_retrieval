import unittest
import ast
from pathlib import Path
from typing import Mapping, Sequence, Any

from src.evaluations.benchmarking.contracts import (
    BenchmarkCase,
    BenchmarkQuery,
    RelevanceAnnotation,
    RetrievedNote,
)
from src.evaluations.benchmarking.adapter import BenchmarkAdapter
from src.evaluations.benchmarking.errors import UnsupportedBenchmarkOperation


# Fake adapter inheriting BenchmarkAdapter and implementing all abstract methods
class FakeAdapter(BenchmarkAdapter):
    name = "fake"

    def load_cases(
        self,
        dataset_path: Path,
        *,
        split: str | None = None,
        limit: int | None = None,
    ) -> Sequence[BenchmarkCase]:
        self._validate_limit(limit)
        return []

    def load_queries(
        self,
        dataset_path: Path,
        *,
        split: str | None = None,
        limit: int | None = None,
    ) -> Sequence[BenchmarkQuery]:
        self._validate_limit(limit)
        return []

    def output_case_name(
        self,
        case: BenchmarkCase,
    ) -> str:
        return self._sanitize_case_id(case.case_id)

    def is_relevant(
        self,
        query: BenchmarkQuery,
        note: RetrievedNote,
    ) -> bool:
        return False

    def gold_relevance_count(
        self,
        query: BenchmarkQuery,
    ) -> int | None:
        return 0

    def result_metadata(
        self,
        query: BenchmarkQuery,
    ) -> Mapping[str, Any]:
        return {}


# Incomplete adapter not inheriting from BenchmarkAdapter
class IncompleteAdapter:
    name = "incomplete"


# Subclass of BenchmarkAdapter missing abstract methods
class MissingMethodsAdapter(BenchmarkAdapter):
    name = "missing_methods"


# Unsupported operations adapter
class IncompleteQueryAdapter(FakeAdapter):
    name = "unsupported_query"

    def load_queries(
        self,
        dataset_path: Path,
        *,
        split: str | None = None,
        limit: int | None = None,
    ) -> Sequence[BenchmarkQuery]:
        raise UnsupportedBenchmarkOperation("Query loading not supported on this adapter")


class TestBenchmarkAdapter(unittest.TestCase):
    def test_abc_instantiation_prevention(self):
        # BenchmarkAdapter cannot be instantiated directly
        with self.assertRaises(TypeError):
            BenchmarkAdapter()  # type: ignore

        # Subclass missing abstract methods cannot be instantiated
        with self.assertRaises(TypeError):
            MissingMethodsAdapter()  # type: ignore

    def test_inheritance_and_type_check(self):
        fake = FakeAdapter()
        # Verify fake adapter inherits BenchmarkAdapter
        self.assertTrue(isinstance(fake, BenchmarkAdapter))

        # Verify uninherited adapter fails isinstance
        incomplete = IncompleteAdapter()
        self.assertFalse(isinstance(incomplete, BenchmarkAdapter))

    def test_method_semantics(self):
        fake = FakeAdapter()
        self.assertEqual(fake.name, "fake")
        self.assertEqual(fake.load_cases(Path("dataset")), [])
        self.assertEqual(fake.load_queries(Path("dataset")), [])

        case = BenchmarkCase(benchmark="locomo", case_id="c/1:a", display_name="Conv 1")
        self.assertEqual(fake.output_case_name(case), "c_1_a")

        query = BenchmarkQuery(benchmark="locomo", query_id="q1", case_id="c1", question="q", gold_answer="a")
        note = RetrievedNote(filename="1.md", path=Path("1.md"), rank=1, score=0.8, text="text")

        self.assertFalse(fake.is_relevant(query, note))
        self.assertEqual(fake.gold_relevance_count(query), 0)
        self.assertEqual(fake.result_metadata(query), {})

    def test_validate_limit_helper(self):
        # Negative limit raises ValueError
        with self.assertRaises(ValueError) as ctx:
            BenchmarkAdapter._validate_limit(-1)
        self.assertIn("Limit must be non-negative", str(ctx.exception))

        # None, 0, positive limits pass without error
        BenchmarkAdapter._validate_limit(None)
        BenchmarkAdapter._validate_limit(0)
        BenchmarkAdapter._validate_limit(10)

    def test_sanitize_case_id_helper(self):
        self.assertEqual(BenchmarkAdapter._sanitize_case_id("case-001"), "case-001")
        self.assertEqual(BenchmarkAdapter._sanitize_case_id("case/001:sub"), "case_001_sub")
        self.assertEqual(BenchmarkAdapter._sanitize_case_id("case!@#$"), "case____")

    def test_unsupported_operations(self):
        unsupported = IncompleteQueryAdapter()
        self.assertTrue(isinstance(unsupported, BenchmarkAdapter))

        with self.assertRaises(UnsupportedBenchmarkOperation) as ctx:
            unsupported.load_queries(Path("dataset"))
        self.assertIn("Query loading not supported on this adapter", str(ctx.exception))

    def test_adapter_dependency_boundaries(self):
        adapter_file = Path(__file__).resolve().parent.parent.parent.parent / "src/evaluations/benchmarking/adapter.py"
        self.assertTrue(adapter_file.exists())
        
        with open(adapter_file, "r", encoding="utf-8") as f:
            tree = ast.parse(f.read())
            
        forbidden_prefixes = ("src.methods", "src.evaluations.l", "src.evaluations.a")
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for prefix in forbidden_prefixes:
                        self.assertFalse(alias.name.startswith(prefix))
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    for prefix in forbidden_prefixes:
                        self.assertFalse(node.module.startswith(prefix))
