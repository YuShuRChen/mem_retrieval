import unittest

from src.evaluations.benchmarking.registry import clear_registry, available_adapters, register_adapter
from src.evaluations.evaluation.runtime import (
    register_builtin_adapters,
    group_queries_by_case,
)
from tests.evaluations.benchmarking.test_adapter import FakeAdapter


class TestEvaluationRuntime(unittest.TestCase):
    def setUp(self):
        clear_registry()

    def tearDown(self):
        clear_registry()

    def test_bootstrap_adapters(self):
        # 1. Empty initially
        self.assertEqual(available_adapters(), ())

        # 2. First bootstrap
        register_builtin_adapters()
        adapters = available_adapters()
        self.assertIn("longmemeval", adapters)
        self.assertIn("atant", adapters)
        self.assertIn("locomo", adapters)

        # 3. Repeated bootstrap is idempotent
        register_builtin_adapters()
        self.assertEqual(len(available_adapters()), 3)

    def test_third_party_adapter_retained(self):
        # Register a third party adapter
        fake = FakeAdapter()
        register_adapter(fake)

        register_builtin_adapters()
        adapters = available_adapters()
        self.assertIn("fake", adapters)
        self.assertIn("longmemeval", adapters)
