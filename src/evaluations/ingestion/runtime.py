"""Unified benchmark ingestion dispatch through registered specifications."""

from pathlib import Path
from typing import Any, Mapping

from src.evaluations.benchmark_bootstrap import register_builtin_benchmarks
from src.evaluations.benchmarking.adapter import BenchmarkAdapter
from src.evaluations.benchmarking.runtime_contracts import CaseRunSummary
from src.evaluations.cli_contracts import CacheMode, CaseSelection, select_cases
from src.evaluations.ingestion.spec_registry import get_ingestion_spec
from src.evaluations.ingestion.specs import IngestionRuntimeContext
from src.evaluations.ingestion.llm_clients import WorkerLLMClients
from src.evaluations.ingestion.errors import LLMClientCreationError
from src.evaluations.ingestion.output import (
    IngestionOutput,
    NullIngestionOutput,
)
from src.llm.factory import DEFAULT_OPENAI_REQUEST_TIMEOUT_SECONDS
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
    output: IngestionOutput | None = None,
) -> CaseRunSummary:
    """Run a benchmark ingestion mode through its registered specification."""

    register_builtin_benchmarks()
    spec = get_ingestion_spec(adapter.name)
    normalized_mode = ingestion_mode.strip().lower()
    runtime = spec.get_runtime(normalized_mode)
    resolved_runtime_options = runtime_options or {}

    def load_selected_cases():
        cases = adapter.load_cases(dataset_path, split=selection.split)
        selected = select_cases(cases, selection)
        if not selected:
            raise ValueError(
                f"No benchmark cases matched the requested selection for benchmark '{adapter.name}'."
            )
        return selected

    configured_api_keys = resolved_runtime_options.get("api_keys")
    if isinstance(configured_api_keys, str):
        raise TypeError(
            "api_keys must be a sequence of complete key strings."
        )
    explicit_api_keys = tuple(
        configured_api_keys
        or (
            (resolved_runtime_options["api_key"],)
            if resolved_runtime_options.get("api_key") is not None
            else ()
        )
    )
    context_runtime_options = dict(resolved_runtime_options)
    context_runtime_options.pop("api_keys", None)
    if normalized_mode == "legacy":
        if len(explicit_api_keys) > 1:
            raise ValueError(
                "Legacy ingestion does not support multiple explicit API keys."
            )
        if explicit_api_keys:
            context_runtime_options["api_key"] = explicit_api_keys[0]
    else:
        context_runtime_options.pop("api_key", None)
        if provider.strip().lower() == "gemini" and len(explicit_api_keys) > 1:
            raise ValueError(
                "Multi-key ingestion is not supported for Gemini by the "
                "current legacy client implementation."
            )

    def create_client(api_key: str | None):
        try:
            return get_llm(
                provider,
                model,
                api_key=api_key,
                base_url=resolved_runtime_options.get("url"),
                json_mode=not resolved_runtime_options.get(
                    "no_json_mode", False
                ),
                request_timeout_seconds=resolved_runtime_options.get(
                    "request_timeout_seconds",
                    DEFAULT_OPENAI_REQUEST_TIMEOUT_SECONDS,
                ),
            )
        except Exception:
            raise LLMClientCreationError(
                "Failed to create an LLM client for an ingestion worker."
            ) from None

    worker_llms = WorkerLLMClients(
        api_keys=explicit_api_keys,
        workers_per_key=workers,
        create_client=create_client,
    )
    context = IngestionRuntimeContext(
        dataset_path=dataset_path,
        output_root=output_root,
        selection=selection,
        provider=provider,
        model=model,
        workers=workers,
        workers_per_key=workers,
        total_workers=worker_llms.total_workers,
        authentication_slot_count=worker_llms.authentication_slot_count,
        cache_mode=cache_mode,
        provider_attempts=provider_attempts,
        validation_attempts=validation_attempts,
        case_attempts=case_attempts,
        runtime_options=context_runtime_options,
        load_selected_cases=load_selected_cases,
        create_llm_for_worker=worker_llms.get,
        output=output or NullIngestionOutput(),
    )
    return runtime(context)
