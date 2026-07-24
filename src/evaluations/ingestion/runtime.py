"""Unified benchmark ingestion dispatch through registered specifications."""

from pathlib import Path
from typing import Any, Mapping

from src.evaluations.benchmark_bootstrap import register_builtin_benchmarks
from src.evaluations.benchmarking.registry import BenchmarkAdapter
from src.evaluations.benchmarking.runtime_contracts import CaseRunSummary
from src.evaluations.cli_contracts import CacheMode, CaseSelection, select_cases
from src.evaluations.ingestion.spec_registry import get_ingestion_spec
from src.evaluations.ingestion.specs import IngestionRuntimeContext
from src.llm.factory import get_llm


def ingest_benchmark(
    *,
    adapter: BenchmarkAdapter,
    dataset_path: Path,
    output_root: Path,
    selection: CaseSelection,
    ingestion_mode: str,
    provider: str,
    model: str,
    workers: int,
    cache_mode: CacheMode,
    provider_attempts: int = 3,
    validation_attempts: int = 3,
    case_attempts: int = 3,
    runtime_options: Mapping[str, Any] | None = None,
) -> CaseRunSummary:
    """Run a benchmark ingestion mode through its registered specification."""

    register_builtin_benchmarks()
    spec = get_ingestion_spec(adapter.name)
    runtime = spec.get_runtime(ingestion_mode)
    resolved_runtime_options = runtime_options or {}

    def load_selected_cases():
        cases = adapter.load_cases(dataset_path, split=selection.split)
        return select_cases(cases, selection)

    def create_llm():
        return get_llm(
            provider,
            model,
            api_key=resolved_runtime_options.get("api_key"),
            base_url=resolved_runtime_options.get("url"),
            json_mode=not resolved_runtime_options.get("no_json_mode", False),
        )

    context = IngestionRuntimeContext(
        dataset_path=dataset_path,
        output_root=output_root,
        selection=selection,
        provider=provider,
        model=model,
        workers=workers,
        cache_mode=cache_mode,
        provider_attempts=provider_attempts,
        validation_attempts=validation_attempts,
        case_attempts=case_attempts,
        runtime_options=resolved_runtime_options,
        load_selected_cases=load_selected_cases,
        create_llm=create_llm,
    )
    return runtime(context)
