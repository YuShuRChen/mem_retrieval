"""Registry for benchmark adapters."""

from typing import Dict, Tuple

from .adapter import BenchmarkAdapter
from .errors import (
    DuplicateBenchmarkAdapterError,
    UnknownBenchmarkAdapterError,
)

_REGISTRY: Dict[str, BenchmarkAdapter] = {}


def normalize_adapter_name(name: str) -> str:
    """Normalize adapter names to a stable lowercase string with underscores instead of hyphens."""
    if not name or not isinstance(name, str):
        raise ValueError("Adapter name must be a non-empty string")
    
    normalized = name.strip().lower().replace("-", "_")
    if not normalized:
        raise ValueError("Adapter name must not be empty")
    return normalized


def register_adapter(
    adapter: BenchmarkAdapter,
    *,
    replace: bool = False,
) -> None:
    """Register a benchmark adapter instance."""
    if not hasattr(adapter, "name"):
        raise ValueError("Adapter must have a 'name' attribute")

    raw_name = adapter.name
    normalized_name = normalize_adapter_name(raw_name)

    # Adapter inheritance check
    if not isinstance(adapter, BenchmarkAdapter):
        raise TypeError("Adapter must inherit from BenchmarkAdapter")

    if normalized_name in _REGISTRY and not replace:
        raise DuplicateBenchmarkAdapterError(
            f"Benchmark adapter '{normalized_name}' is already registered. "
            "Use replace=True to overwrite."
        )

    _REGISTRY[normalized_name] = adapter


def get_adapter(name: str) -> BenchmarkAdapter:
    """Retrieve a registered benchmark adapter by name."""
    normalized_name = normalize_adapter_name(name)
    if normalized_name not in _REGISTRY:
        avail = available_adapters()
        raise UnknownBenchmarkAdapterError(
            f"Unknown benchmark adapter '{normalized_name}'. "
            f"Available adapters: {avail}"
        )
    return _REGISTRY[normalized_name]


def has_adapter(name: str) -> bool:
    """Check if an adapter is registered."""
    try:
        normalized_name = normalize_adapter_name(name)
        return normalized_name in _REGISTRY
    except ValueError:
        return False


def available_adapters() -> Tuple[str, ...]:
    """Return all registered adapter names in stable sorted order."""
    return tuple(sorted(_REGISTRY.keys()))


def clear_registry() -> None:
    """Clear the registry (mainly for test isolation)."""
    _REGISTRY.clear()
