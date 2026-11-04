"""Capabilities exposed by built-in benchmarks."""

from dataclasses import dataclass


@dataclass(frozen=True)
class BenchmarkCapabilities:
    benchmark: str
    supports_production_ingestion: bool
    supports_retrieval_evaluation: bool
    supports_answer_evaluation: bool
    limitations: tuple[str, ...] = ()


def get_benchmark_capabilities(benchmark: str) -> BenchmarkCapabilities:
    benchmark_norm = benchmark.strip().lower()
    if benchmark_norm == "longmemeval":
        return BenchmarkCapabilities(
            benchmark="longmemeval",
            supports_production_ingestion=True,
            supports_retrieval_evaluation=True,
            supports_answer_evaluation=True,
        )
    if benchmark_norm == "atant":
        return BenchmarkCapabilities(
            benchmark="atant",
            supports_production_ingestion=True,
            supports_retrieval_evaluation=True,
            supports_answer_evaluation=True,
        )
    if benchmark_norm == "locomo":
        return BenchmarkCapabilities(
            benchmark="locomo",
            supports_production_ingestion=True,
            supports_retrieval_evaluation=True,
            supports_answer_evaluation=True,
            limitations=("Image evidence is represented by released text captions.",),
        )
    raise ValueError(f"Unknown benchmark: {benchmark}")
