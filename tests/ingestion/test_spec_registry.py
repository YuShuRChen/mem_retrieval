import pytest

from src.benchmarks.ingestion_builtins import (
    build_builtin_ingestion_profile_registry,
)
from src.benchmarks.ingestion_profiles import ATANT_PROFILE
from src.benchmarks.ingestion_registry import (
    BenchmarkIngestionProfileRegistry,
)


def test_profile_registry_starts_empty():
    registry = BenchmarkIngestionProfileRegistry()
    assert registry.available() == ()


def test_profile_registration_and_lookup_are_explicit():
    registry = BenchmarkIngestionProfileRegistry()
    registry.register(ATANT_PROFILE)
    assert registry.get(" ATANT ") is ATANT_PROFILE


def test_duplicate_profile_is_rejected():
    registry = BenchmarkIngestionProfileRegistry()
    registry.register(ATANT_PROFILE)
    with pytest.raises(ValueError, match="already registered"):
        registry.register(ATANT_PROFILE)


def test_builtin_factory_returns_independent_registries():
    first = build_builtin_ingestion_profile_registry()
    second = build_builtin_ingestion_profile_registry()
    assert first is not second
    assert first.available() == ("atant", "locomo", "longmemeval")
