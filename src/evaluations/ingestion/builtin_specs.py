"""Built-in benchmark ingestion runtime registrations."""

from __future__ import annotations

from src.evaluations.atant_legacy_runtime import run_atant_legacy_ingestion
from src.evaluations.atant_runtime import run_atant_four_pass_ingestion
from src.evaluations.cli_contracts import CacheMode
from src.evaluations.ingestion.spec_registry import (
    get_ingestion_spec,
    has_ingestion_spec,
    register_ingestion_spec,
)
from src.evaluations.ingestion.specs import (
    BenchmarkIngestionSpec,
    IngestionRuntimeContext,
)
from src.evaluations.ingestion.deferred_runtime import (
    DEFAULT_DEFERRED_BACKOFF_MULTIPLIER,
    DEFAULT_DEFERRED_INITIAL_WAIT_SECONDS,
    DEFAULT_DEFERRED_MAX_ATTEMPTS,
    DEFAULT_DEFERRED_MAX_WAIT_SECONDS,
    DeferredRetryConfig,
)
from src.evaluations.locomo_runtime import run_locomo_ingestion
from src.evaluations.longmemeval_runtime import run_longmemeval_ingestion


def _deferred_retry_config(
    context: IngestionRuntimeContext,
) -> DeferredRetryConfig:
    return DeferredRetryConfig(
        initial_wait_seconds=float(
            context.runtime_options.get(
                "deferred_initial_wait_seconds",
                DEFAULT_DEFERRED_INITIAL_WAIT_SECONDS,
            )
        ),
        backoff_multiplier=float(
            context.runtime_options.get(
                "deferred_backoff_multiplier",
                DEFAULT_DEFERRED_BACKOFF_MULTIPLIER,
            )
        ),
        max_wait_seconds=float(
            context.runtime_options.get(
                "deferred_max_wait_seconds",
                DEFAULT_DEFERRED_MAX_WAIT_SECONDS,
            )
        ),
        max_attempts=int(
            context.runtime_options.get(
                "deferred_max_attempts",
                DEFAULT_DEFERRED_MAX_ATTEMPTS,
            )
        ),
    )


def _run_longmemeval(context: IngestionRuntimeContext):
    return run_longmemeval_ingestion(
        cases_to_run=context.load_selected_cases(),
        base_out_dir=context.output_root,
        create_llm_for_worker=context.create_llm_for_worker,
        provider=context.provider,
        model=context.model,
        workers=context.total_workers,
        no_cache=context.cache_mode == CacheMode.DISABLED,
        refresh_cache=context.cache_mode == CacheMode.REFRESH,
        provider_attempts=context.provider_attempts,
        validation_attempts=context.validation_attempts,
        case_attempts=context.case_attempts,
        retry_failed_cases_until_complete=context.runtime_options.get(
            "retry_failed_cases_until_complete",
            False,
        ),
        deferred_retry_config=_deferred_retry_config(context),
        output=context.output,
        model_context_limit=context.runtime_options["model_context_limit"],
        model_output_limit=context.runtime_options["model_output_limit"],
    )


def _run_atant_four_pass(context: IngestionRuntimeContext):
    return run_atant_four_pass_ingestion(
        cases_to_run=context.load_selected_cases(),
        base_out_dir=context.output_root,
        create_llm_for_worker=context.create_llm_for_worker,
        provider=context.provider,
        model=context.model,
        workers=context.total_workers,
        no_cache=context.cache_mode == CacheMode.DISABLED,
        refresh_cache=context.cache_mode == CacheMode.REFRESH,
        provider_attempts=context.provider_attempts,
        validation_attempts=context.validation_attempts,
        case_attempts=context.case_attempts,
        retry_failed_cases_until_complete=context.runtime_options.get(
            "retry_failed_cases_until_complete",
            False,
        ),
        deferred_retry_config=_deferred_retry_config(context),
        output=context.output,
        model_context_limit=context.runtime_options["model_context_limit"],
        model_output_limit=context.runtime_options["model_output_limit"],
    )


def _run_atant_legacy(context: IngestionRuntimeContext):
    return run_atant_legacy_ingestion(
        dataset_path=context.dataset_path,
        base_out_dir=context.output_root,
        split=context.selection.split,
        limit=context.selection.limit,
        provider=context.provider,
        model=context.model,
        api_key=context.runtime_options.get("api_key"),
        base_url=context.runtime_options.get("url"),
        no_cache=context.cache_mode == CacheMode.DISABLED,
        no_json_mode=context.runtime_options.get("no_json_mode", False),
        output=context.output,
    )


def _run_locomo(context: IngestionRuntimeContext):
    return run_locomo_ingestion(
        cases_to_run=context.load_selected_cases(),
        base_out_dir=context.output_root,
        create_llm_for_worker=context.create_llm_for_worker,
        provider=context.provider,
        model=context.model,
        workers=context.total_workers,
        rendering_mode=context.runtime_options.get(
            "rendering_mode", "speaker_caption"
        ),
        no_cache=context.cache_mode == CacheMode.DISABLED,
        refresh_cache=context.cache_mode == CacheMode.REFRESH,
        provider_attempts=context.provider_attempts,
        validation_attempts=context.validation_attempts,
        case_attempts=context.case_attempts,
        retry_failed_cases_until_complete=context.runtime_options.get(
            "retry_failed_cases_until_complete",
            False,
        ),
        deferred_retry_config=_deferred_retry_config(context),
        output=context.output,
        model_context_limit=context.runtime_options["model_context_limit"],
        model_output_limit=context.runtime_options["model_output_limit"],
    )


def _builtin_specs() -> tuple[BenchmarkIngestionSpec, ...]:
    return (
        BenchmarkIngestionSpec(
            benchmark="longmemeval",
            runtimes_by_mode={"four-pass": _run_longmemeval},
        ),
        BenchmarkIngestionSpec(
            benchmark="atant",
            runtimes_by_mode={
                "four-pass": _run_atant_four_pass,
                "legacy": _run_atant_legacy,
            },
        ),
        BenchmarkIngestionSpec(
            benchmark="locomo",
            runtimes_by_mode={"four-pass": _run_locomo},
        ),
    )


def register_builtin_ingestion_specs() -> None:
    """Idempotently register built-ins while rejecting name conflicts."""

    for spec in _builtin_specs():
        if has_ingestion_spec(spec.benchmark):
            if get_ingestion_spec(spec.benchmark) != spec:
                raise ValueError(
                    "Conflicting ingestion spec registered for built-in name "
                    f"{spec.benchmark!r}"
                )
            continue
        register_ingestion_spec(spec)
