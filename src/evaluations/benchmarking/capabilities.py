"""Capabilities and supported operating modes for built-in benchmarks."""

from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass(frozen=True)
class BenchmarkCapabilities:
    benchmark: str
    ingestion_modes: Tuple[str, ...]
    default_ingestion_mode: Optional[str]
    supports_production_ingestion: bool
    supports_retrieval_evaluation: bool
    supports_answer_evaluation: bool
    rendering_modes: Tuple[str, ...] = ()
    default_rendering_mode: Optional[str] = None
    limitations: Tuple[str, ...] = ()


def get_benchmark_capabilities(benchmark: str) -> BenchmarkCapabilities:
    benchmark_norm = benchmark.strip().lower()
    if benchmark_norm == "longmemeval":
        return BenchmarkCapabilities(
            benchmark="longmemeval",
            ingestion_modes=("four-pass",),
            default_ingestion_mode="four-pass",
            supports_production_ingestion=True,
            supports_retrieval_evaluation=True,
            supports_answer_evaluation=True,
            rendering_modes=("default",),
            default_rendering_mode="default",
        )
    if benchmark_norm == "atant":
        return BenchmarkCapabilities(
            benchmark="atant",
            ingestion_modes=("four-pass", "legacy"),
            default_ingestion_mode="four-pass",
            supports_production_ingestion=True,
            supports_retrieval_evaluation=True,
            supports_answer_evaluation=False,
            rendering_modes=("default",),
            default_rendering_mode="default",
        )
    if benchmark_norm == "locomo":
        return BenchmarkCapabilities(
            benchmark="locomo",
            ingestion_modes=("four-pass",),
            default_ingestion_mode="four-pass",
            supports_production_ingestion=True,
            supports_retrieval_evaluation=True,
            supports_answer_evaluation=False,
            rendering_modes=("raw_text", "speaker_text", "speaker_caption"),
            default_rendering_mode="speaker_caption",
        )
    raise ValueError(f"Unknown benchmark: {benchmark}")
