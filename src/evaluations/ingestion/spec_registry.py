"""Registry for benchmark ingestion runtime specifications."""

from __future__ import annotations

from src.evaluations.ingestion.specs import BenchmarkIngestionSpec


_SPECS: dict[str, BenchmarkIngestionSpec] = {}


def register_ingestion_spec(spec: BenchmarkIngestionSpec) -> None:
    """Register a specification without replacing existing registrations."""

    key = spec.benchmark.strip().lower()
    if not key:
        raise ValueError("Benchmark name cannot be empty.")
    if key in _SPECS:
        raise ValueError(f"Ingestion spec already registered: {key}")
    _SPECS[key] = spec


def get_ingestion_spec(benchmark: str) -> BenchmarkIngestionSpec:
    """Return the registered specification for a benchmark."""

    key = benchmark.strip().lower()
    try:
        return _SPECS[key]
    except KeyError as exc:
        available = ", ".join(sorted(_SPECS))
        raise ValueError(
            f"No ingestion specification registered for {benchmark!r}. "
            f"Available benchmarks: {available}"
        ) from exc


def has_ingestion_spec(benchmark: str) -> bool:
    """Return whether a benchmark has an ingestion specification."""

    return benchmark.strip().lower() in _SPECS
