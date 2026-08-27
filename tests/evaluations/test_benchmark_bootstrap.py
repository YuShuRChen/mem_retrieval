import pytest
import src.evaluations.benchmarking.registry
from src.evaluations.benchmark_bootstrap import (
    register_builtin_adapters,
    get_builtin_adapter,
    available_builtin_benchmarks,
)
from src.evaluations.benchmarking.registry import clear_registry, register_adapter
from src.evaluations.benchmarking.adapter import BenchmarkAdapter


class FakeConflictingAdapter(BenchmarkAdapter):
    @property
    def name(self) -> str:
        return "atant"
        
    def load_cases(self, *args, **kwargs):
        return []
        
    def load_queries(self, *args, **kwargs):
        return []

    def output_case_name(self, case):
        return "fake"

    def is_relevant(self, query, note):
        return False

    def gold_relevance_count(self, query):
        return 0

    def result_metadata(self, query):
        return {}


def test_bootstrap_idempotency_and_conflicts():
    # 1. Clear registry to start fresh
    src.evaluations.benchmarking.registry._REGISTRY.clear()
    
    # 2. Register first time
    register_builtin_adapters()
    assert "atant" in src.evaluations.benchmarking.registry._REGISTRY
    assert "longmemeval" in src.evaluations.benchmarking.registry._REGISTRY
    assert "locomo" in src.evaluations.benchmarking.registry._REGISTRY
    
    # 3. Register second time (should be idempotent and not fail)
    register_builtin_adapters()
    
    # 4. Conflict check
    src.evaluations.benchmarking.registry._REGISTRY.clear()
    
    # Register conflict first
    conflict = FakeConflictingAdapter()
    src.evaluations.benchmarking.registry._REGISTRY["atant"] = conflict
    
    with pytest.raises(ValueError, match="Conflicting adapter registered for built-in name 'atant'"):
        register_builtin_adapters()

    # Clean up again
    src.evaluations.benchmarking.registry._REGISTRY.clear()
    register_builtin_adapters()
    
    # Test helper
    adapter = get_builtin_adapter("atant")
    assert adapter.name == "atant"
    
    assert "atant" in available_builtin_benchmarks()
