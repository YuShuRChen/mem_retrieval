import unittest
import ast
from pathlib import Path
from typing import Mapping, Sequence, Any

from src.evaluations.benchmarking.contracts import (
    BenchmarkCase,
    BenchmarkQuery,
    RetrievedNote,
)
from src.evaluations.benchmarking.adapter import (
    BenchmarkAdapter,
    supports_case_loading,
    supports_query_loading,
)
from src.evaluations.benchmarking.errors import UnsupportedBenchmarkOperation

# Fake adapter implemented without inheritance
class FakeAdapter:
    name = "fake"

    def load_cases(
        self,
        dataset_path: Path,
        *,
        split: str | None = None,
        limit: int | None = None,
    ) -> Sequence[BenchmarkCase]:
        return []

    def load_queries(
        self,
        dataset_path: Path,
        *,
        split: str | None = None,
        limit: int | None = None,
    ) -> Sequence[BenchmarkQuery]:
        return []

    def output_case_name(
        self,
        case: BenchmarkCase,
    ) -> str:
        return case.display_name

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


# Incomplete adapter
class IncompleteAdapter:
    name = "incomplete"
    # missing load_cases, load_queries, etc.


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
    def test_protocol_compatibility(self):
        fake = FakeAdapter()
        
        # Verify complete fake adapter satisfies BenchmarkAdapter structurally via runtime checkable protocol
        self.assertTrue(isinstance(fake, BenchmarkAdapter))
        
        # Verify incomplete object does not satisfy the protocol
        incomplete = IncompleteAdapter()
        self.assertFalse(isinstance(incomplete, BenchmarkAdapter))

    def test_method_semantics(self):
        fake = FakeAdapter()
        self.assertEqual(fake.name, "fake")
        self.assertEqual(fake.load_cases(Path("dataset")), [])
        self.assertEqual(fake.load_queries(Path("dataset")), [])
        
        case = BenchmarkCase(benchmark="locomo", case_id="c1", display_name="Conv 1")
        self.assertEqual(fake.output_case_name(case), "Conv 1")
        
        query = BenchmarkQuery(benchmark="locomo", query_id="q1", case_id="c1", question="q", gold_answer="a")
        note = RetrievedNote(filename="1.md", path=Path("1.md"), rank=1, score=0.8, text="text")
        
        self.assertFalse(fake.is_relevant(query, note))
        self.assertEqual(fake.gold_relevance_count(query), 0)
        self.assertEqual(fake.result_metadata(query), {})
        
        # Verify capability helper detection
        self.assertTrue(supports_case_loading(fake))
        self.assertTrue(supports_query_loading(fake))

    def test_unsupported_operations(self):
        unsupported = IncompleteQueryAdapter()
        self.assertTrue(isinstance(unsupported, BenchmarkAdapter))
        self.assertTrue(supports_case_loading(unsupported))
        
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
