"""Construct the built-in benchmark ingestion profile registry."""

from src.benchmarks.ingestion_profiles import (
    ATANT_PROFILE,
    LOCOMO_PROFILE,
    LONGMEMEVAL_PROFILE,
)
from src.benchmarks.ingestion_registry import (
    BenchmarkIngestionProfileRegistry,
)


def build_builtin_ingestion_profile_registry(
) -> BenchmarkIngestionProfileRegistry:
    registry = BenchmarkIngestionProfileRegistry()
    for profile in (ATANT_PROFILE, LOCOMO_PROFILE, LONGMEMEVAL_PROFILE):
        registry.register(profile)
    return registry
