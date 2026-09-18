"""Explicit construction helpers for built-in benchmark adapters."""

from typing import Tuple

from src.benchmarks.adapter import BenchmarkAdapter
from src.benchmarks.registry import (
    available_adapters,
    get_adapter,
    has_adapter,
    register_adapter,
)


def register_builtin_adapters() -> None:
    """Idempotently registers built-in benchmark adapters.
    
    If there is an existing conflict with a third-party adapter having a built-in
    benchmark name, a ValueError is raised.
    """
    from src.benchmarks.longmemeval import LongMemEvalAdapter
    from src.benchmarks.atant import AtantAdapter
    from src.benchmarks.locomo import LocomoAdapter

    builtins = {
        "longmemeval": LongMemEvalAdapter,
        "atant": AtantAdapter,
        "locomo": LocomoAdapter,
    }

    for name, adapter_cls in builtins.items():
        if has_adapter(name):
            existing = get_adapter(name)
            if not isinstance(existing, adapter_cls):
                raise ValueError(
                    f"Conflicting adapter registered for built-in name '{name}': {existing}"
                )
        else:
            register_adapter(adapter_cls())


def register_builtin_benchmarks() -> None:
    """Register built-in benchmark adapters without ingestion side effects."""

    register_builtin_adapters()


def get_builtin_adapter(name: str) -> BenchmarkAdapter:
    """Registers built-in adapters and retrieves the requested adapter by name."""
    register_builtin_adapters()
    return get_adapter(name)


def available_builtin_benchmarks() -> Tuple[str, ...]:
    """Returns the names of all supported built-in benchmarks."""
    return ("atant", "locomo", "longmemeval")
