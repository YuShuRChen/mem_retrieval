"""Errors raised while loading and normalizing benchmarks."""


class BenchmarkingError(RuntimeError):
    """Base error for benchmark adapter and registry failures."""


class BenchmarkAdapterError(BenchmarkingError):
    """Base error raised by benchmark adapters."""


class BenchmarkDataError(BenchmarkAdapterError):
    """Raised when a benchmark dataset cannot be parsed or normalized."""


class UnsupportedBenchmarkOperation(BenchmarkAdapterError):
    """Raised when an adapter does not implement a requested operation."""


class DuplicateBenchmarkAdapterError(BenchmarkingError):
    """Raised when registering an adapter with a name that already exists."""


class UnknownBenchmarkAdapterError(BenchmarkingError):
    """Raised when retrieving an adapter that is not registered."""
