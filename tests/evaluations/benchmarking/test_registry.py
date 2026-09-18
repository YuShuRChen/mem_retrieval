import unittest
import ast
from pathlib import Path

from src.benchmarks.registry import (
    register_adapter,
    get_adapter,
    has_adapter,
    available_adapters,
    clear_registry,
    normalize_adapter_name,
)
from src.benchmarks.errors import (
    DuplicateBenchmarkAdapterError,
    UnknownBenchmarkAdapterError,
)
from tests.evaluations.benchmarking.test_adapter import FakeAdapter, IncompleteAdapter

class TestRegistry(unittest.TestCase):
    def setUp(self):
        # 12. Registry isolation: ensure we start empty for each test
        clear_registry()

    def tearDown(self):
        # Prevent registry pollution across tests
        clear_registry()

    def test_empty_registry(self):
        self.assertEqual(available_adapters(), ())
        self.assertFalse(has_adapter("fake"))

    def test_registration_and_retrieval(self):
        fake = FakeAdapter()
        register_adapter(fake)
        
        self.assertTrue(has_adapter("fake"))
        self.assertTrue(has_adapter(" Fake "))
        self.assertEqual(get_adapter("fake"), fake)
        self.assertEqual(available_adapters(), ("fake",))

    def test_name_normalization(self):
        self.assertEqual(normalize_adapter_name(" Fake "), "fake")
        self.assertEqual(normalize_adapter_name("MY-BENCHMARK"), "my_benchmark")
        
        with self.assertRaises(ValueError):
            normalize_adapter_name("")
        with self.assertRaises(ValueError):
            normalize_adapter_name("   ")

    def test_duplicate_rejection(self):
        fake1 = FakeAdapter()
        register_adapter(fake1)
        
        # Second registration of same name fails by default
        fake2 = FakeAdapter()
        with self.assertRaises(DuplicateBenchmarkAdapterError):
            register_adapter(fake2)

    def test_explicit_replacement(self):
        fake1 = FakeAdapter()
        register_adapter(fake1)
        
        # Second registration with replace=True succeeds
        class AnotherFake(FakeAdapter):
            pass
        fake2 = AnotherFake()
        register_adapter(fake2, replace=True)
        self.assertEqual(get_adapter("fake"), fake2)

    def test_unknown_lookup(self):
        with self.assertRaises(UnknownBenchmarkAdapterError) as ctx:
            get_adapter("missing")
        
        # Error message should mention requested name and available list
        self.assertIn("missing", str(ctx.exception))
        self.assertIn("Available adapters", str(ctx.exception))

    def test_stable_ordering(self):
        class AdapterA(FakeAdapter):
            name = "c_adapter"
        class AdapterB(FakeAdapter):
            name = "a_adapter"
        class AdapterC(FakeAdapter):
            name = "b_adapter"

        register_adapter(AdapterA())
        register_adapter(AdapterB())
        register_adapter(AdapterC())

        # Returns stable sorted list
        self.assertEqual(available_adapters(), ("a_adapter", "b_adapter", "c_adapter"))

    def test_explicit_registration_of_all_adapters(self):
        from src.benchmarks.atant import AtantAdapter
        from src.benchmarks.locomo import LocomoAdapter
        from src.benchmarks.longmemeval import LongMemEvalAdapter
        
        register_adapter(LongMemEvalAdapter())
        register_adapter(AtantAdapter())
        register_adapter(LocomoAdapter())
        
        self.assertEqual(
            available_adapters(),
            ("atant", "locomo", "longmemeval")
        )

    def test_missing_name_attribute(self):
        class NoNameAdapter:
            pass
        with self.assertRaises(ValueError):
            register_adapter(NoNameAdapter()) # type: ignore

    def test_incomplete_adapter_rejection(self):
        incomplete = IncompleteAdapter()
        with self.assertRaises(TypeError):
            register_adapter(incomplete) # type: ignore

    def test_registry_dependency_boundaries(self):
        registry_file = Path(__file__).resolve().parent.parent.parent.parent / "src/benchmarks/registry.py"
        self.assertTrue(registry_file.exists())
        
        with open(registry_file, "r", encoding="utf-8") as f:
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
