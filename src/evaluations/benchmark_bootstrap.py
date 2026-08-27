from typing import Tuple

from .benchmarking.adapter import BenchmarkAdapter
from .benchmarking.registry import (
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
    from .benchmarks.longmemeval import LongMemEvalAdapter
    from .benchmarks.atant import AtantAdapter
    from .benchmarks.locomo import LocomoAdapter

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
    """Register built-in dataset adapters and ingestion runtime specs."""

    register_builtin_adapters()
    from .ingestion.builtin_specs import register_builtin_ingestion_specs

    register_builtin_ingestion_specs()


def get_builtin_adapter(name: str) -> BenchmarkAdapter:
    """Registers built-in adapters and retrieves the requested adapter by name."""
    register_builtin_benchmarks()
    return get_adapter(name)


def available_builtin_benchmarks() -> Tuple[str, ...]:
    """Returns the names of all supported built-in benchmarks."""
    return ("atant", "locomo", "longmemeval")
