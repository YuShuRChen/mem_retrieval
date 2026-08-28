"""Contracts for mapping benchmark ingestion modes to execution runtimes."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Mapping, Sequence

from src.evaluations.benchmarking.contracts import BenchmarkCase
from src.evaluations.benchmarking.runtime_contracts import CaseRunSummary
from src.evaluations.cli_contracts import CacheMode, CaseSelection
from src.evaluations.ingestion.output import IngestionOutput


@dataclass(frozen=True)
class IngestionRuntimeContext:
    """Inputs shared by normalized benchmark ingestion runtime callables."""

    dataset_path: Path
    output_root: Path
    selection: CaseSelection
    provider: str
    model: str
    workers: int
    workers_per_key: int
    total_workers: int
    authentication_slot_count: int
    cache_mode: CacheMode
    provider_attempts: int
    validation_attempts: int
    case_attempts: int
    runtime_options: Mapping[str, Any] = field(repr=False)
    load_selected_cases: Callable[[], Sequence[BenchmarkCase]] = field(
        repr=False
    )
    create_llm_for_worker: Callable[[int], Any] = field(repr=False)
    output: IngestionOutput = field(repr=False)


IngestionRuntime = Callable[[IngestionRuntimeContext], CaseRunSummary]


@dataclass(frozen=True)
class BenchmarkIngestionSpec:
    """Runtime implementations registered for one benchmark."""

    benchmark: str
    runtimes_by_mode: Mapping[str, IngestionRuntime]

    def __post_init__(self) -> None:
        benchmark = self.benchmark.strip().lower()
        if not benchmark:
            raise ValueError("Benchmark name cannot be empty.")
        normalized = {
            mode.strip().lower(): runtime
            for mode, runtime in self.runtimes_by_mode.items()
        }
        if not normalized or any(not mode for mode in normalized):
            raise ValueError("At least one non-empty ingestion mode is required.")
        object.__setattr__(self, "benchmark", benchmark)
        object.__setattr__(
            self,
            "runtimes_by_mode",
            MappingProxyType(normalized),
        )

    def get_runtime(self, mode: str) -> IngestionRuntime:
        normalized_mode = mode.strip().lower()
        try:
            return self.runtimes_by_mode[normalized_mode]
        except KeyError as exc:
            supported = ", ".join(sorted(self.runtimes_by_mode))
            raise ValueError(
                f"Unsupported ingestion mode {mode!r} for "
                f"{self.benchmark!r}. Supported modes: {supported}"
            ) from exc
