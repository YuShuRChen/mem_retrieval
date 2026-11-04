"""Composition root and CLI for ingesting benchmark datasets."""

import argparse
import math
import os
import re
import sys
from pathlib import Path
from typing import Mapping, MutableMapping, Optional, Sequence

# Setup sys.path for direct execution support
if __name__ == "__main__" and __package__ is None:
    repo_root = str(Path(__file__).resolve().parent.parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    __package__ = "src.commands"

from src.benchmarks.bootstrap import get_builtin_adapter
from src.benchmarks.capabilities import get_benchmark_capabilities
from src.benchmarks.ingestion_builtins import (
    build_builtin_ingestion_profile_registry,
)
from src.benchmarks.selection import CaseSelection, select_cases
from src.commands.ingestion_options import IngestionOptions
from src.ingestion.contracts import CacheMode
from src.ingestion.contracts import IngestionRunConfig
from src.ingestion.deferred_runtime import (
    DEFAULT_DEFERRED_BACKOFF_MULTIPLIER,
    DEFAULT_DEFERRED_INITIAL_WAIT_SECONDS,
    DEFAULT_DEFERRED_MAX_ATTEMPTS,
    DEFAULT_DEFERRED_MAX_WAIT_SECONDS,
    DeferredRetryConfig,
)
from src.ingestion.errors import LLMClientCreationError
from src.ingestion.llm_clients import WorkerLLMClients
from src.ingestion.request_limiter import AdaptiveRequestLimiter, LimitedLLMClient
from src.ingestion.registry import IngestionMethodRegistry
from src.ingestion.results import CaseRunSummary
from src.ingestion.runtime import run_ingestion as run_normalized_ingestion
from src.methods.tag_graph.ingestion.method import FourPassIngestionMethod
from src.methods.tag_graph.ingestion.settings import FourPassIngestionSettings


from src.llm.factory import SUPPORTED_PROVIDERS
from src.llm.factory import DEFAULT_OPENAI_REQUEST_TIMEOUT_SECONDS
from src.ingestion.output import (
    IngestionOutput,
    NullIngestionOutput,
)
from src.ingestion.terminal_output import (
    TerminalIngestionOutput,
)


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]

BENCHMARK_SUPPORTED_INGESTION_METHODS: Mapping[str, tuple[str, ...]] = {
    "longmemeval": ("four-pass",),
    "atant": ("four-pass",),
    "locomo": ("four-pass",),
}
BENCHMARK_DEFAULT_INGESTION_METHODS: Mapping[str, str] = {
    "longmemeval": "four-pass",
    "atant": "four-pass",
    "locomo": "four-pass",
}


def get_supported_ingestion_methods(benchmark: str) -> tuple[str, ...]:
    key = benchmark.strip().lower()
    try:
        return BENCHMARK_SUPPORTED_INGESTION_METHODS[key]
    except KeyError as error:
        raise ValueError(
            "No ingestion-method compatibility is registered for "
            f"benchmark {benchmark!r}."
        ) from error


def get_default_ingestion_method(benchmark: str) -> str:
    key = benchmark.strip().lower()
    try:
        return BENCHMARK_DEFAULT_INGESTION_METHODS[key]
    except KeyError as error:
        raise ValueError(
            "No default ingestion method is registered for "
            f"benchmark {benchmark!r}."
        ) from error



def load_environment_file(
    path: Path,
    *,
    environ: MutableMapping[str, str] | None = None,
) -> None:
    """Load simple dotenv assignments without overriding exported values."""

    target = os.environ if environ is None else environ
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            continue
        value = value.strip()
        if (
            len(value) >= 2
            and value[0] == value[-1]
            and value[0] in ("'", '"')
        ):
            value = value[1:-1]
        target.setdefault(key, value)


def environment_api_keys(
    provider: str,
    *,
    environ: Mapping[str, str] | None = None,
) -> tuple[str, ...]:
    """Return numbered provider keys, falling back to the singular key."""

    source = os.environ if environ is None else environ
    provider_name = provider.strip().upper()
    base_name = f"{provider_name}_API_KEY"
    numbered = []
    pattern = re.compile(rf"^{re.escape(base_name)}_(\d+)$")
    for name, value in source.items():
        match = pattern.fullmatch(name)
        if match:
            numbered.append((int(match.group(1)), value))
    if numbered:
        numbered.sort(key=lambda item: item[0])
        return normalize_api_keys([value for _, value in numbered])
    singular = source.get(base_name)
    if singular:
        return normalize_api_keys([singular])
    return ()


def normalize_api_keys(values: Sequence[str] | None) -> tuple[str, ...]:
    """Normalize repeated CLI API-key values without exposing their contents."""

    if isinstance(values, str):
        raise TypeError(
            "API keys must be provided as a sequence of complete key strings."
        )
    keys = tuple(value.strip() for value in values or ())
    if any(not key for key in keys):
        raise ValueError("API keys cannot be empty.")
    return keys


def select_api_key_range(
    api_keys: Sequence[str],
    *,
    start: int | None = None,
    end: int | None = None,
) -> tuple[str, ...]:
    """Select a 1-based inclusive range from ordered resolved API keys."""

    keys = normalize_api_keys(api_keys)
    if start is None and end is None:
        return keys
    if isinstance(start, bool) or (
        start is not None and not isinstance(start, int)
    ):
        raise TypeError("API key range start must be an integer.")
    if isinstance(end, bool) or (
        end is not None and not isinstance(end, int)
    ):
        raise TypeError("API key range end must be an integer.")
    if not keys:
        raise ValueError(
            "API key range selection requires at least one resolved API key."
        )

    first = 1 if start is None else start
    last = len(keys) if end is None else end
    if first < 1:
        raise ValueError("API key range start must be at least 1.")
    if last < 1:
        raise ValueError("API key range end must be at least 1.")
    if first > last:
        raise ValueError(
            "API key range start must not be greater than its end."
        )
    if last > len(keys):
        raise ValueError(
            f"API key range end {last} exceeds the {len(keys)} resolved "
            "API keys."
        )

    return keys[first - 1:last]


def parse_ingestion_args(args_list: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unified Ingestion CLI for Benchmarks.")
    parser.add_argument("--benchmark", required=True, choices=["longmemeval", "atant", "locomo"],
                        help="Benchmark name to ingest")
    parser.add_argument("--dataset", required=True, help="Path to the dataset file")
    parser.add_argument("--output-root", required=True, help="Root directory for saving pre-extracted cases")
    parser.add_argument("--split", default=None, help="Benchmark dataset split")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of cases to process")
    parser.add_argument("--start-index", type=int, default=None, help="Slicing start index")
    parser.add_argument("--end-index", type=int, default=None, help="Slicing end index")
    parser.add_argument(
        "--case-id",
        action="append",
        default=[],
        help="Select one exact case ID; repeat to preserve an explicit pilot order",
    )
    parser.add_argument("--provider", required=True, choices=SUPPORTED_PROVIDERS,
                        help="LLM provider name")
    parser.add_argument("--model", default=None, help="LLM model name")
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of concurrent workers per authentication slot",
    )
    parser.add_argument("--ingestion-mode", default=None,
                        help="Ingestion mode/algorithm")
    parser.add_argument("--rendering-mode", default=None, help="Interaction rendering mode/policy")
    parser.add_argument("--model-context-limit", type=int, default=None, help="Model context window token limit")
    parser.add_argument("--model-output-limit", type=int, default=None, help="Model maximum output token limit")

    cache_group = parser.add_mutually_exclusive_group()
    cache_group.add_argument("--no-cache", action="store_true", help="Disable cache reading and writing")
    cache_group.add_argument("--refresh-cache", action="store_true", help="Write new responses without reading cached ones")

    parser.add_argument("--provider-attempts", type=int, default=3, help="Max provider request retries")
    parser.add_argument("--validation-attempts", type=int, default=3, help="Max concept schema parsing retries")
    parser.add_argument("--case-attempts", type=int, default=3, help="Max whole-case retries")
    parser.add_argument(
        "--retry-failed-cases-until-complete",
        action="store_true",
        help=(
            "Retry eligible failed cases in deferred rounds until they "
            "succeed. Structural and transient provider failures are "
            "eligible; deterministic case failures remain terminal."
        ),
    )
    parser.add_argument(
        "--fallback-exhausted-extraction-to-empty",
        action="store_true",
        help=(
            "After all grounded Pass 1/2 extraction and repair attempts are "
            "exhausted, preserve the interaction as a candidate-free note "
            "instead of abandoning the remainder of its case."
        ),
    )
    parser.add_argument(
        "--deferred-initial-wait",
        type=float,
        default=DEFAULT_DEFERRED_INITIAL_WAIT_SECONDS,
        metavar="SECONDS",
        help=(
            "Seconds each failed case waits before its first independent "
            "deferred retry. "
            f"Default: {DEFAULT_DEFERRED_INITIAL_WAIT_SECONDS:g}."
        ),
    )
    parser.add_argument(
        "--deferred-backoff-multiplier",
        type=float,
        default=DEFAULT_DEFERRED_BACKOFF_MULTIPLIER,
        metavar="FACTOR",
        help=(
            "Multiplier applied to each case's successive deferred waits. "
            f"Default: {DEFAULT_DEFERRED_BACKOFF_MULTIPLIER:g}."
        ),
    )
    parser.add_argument(
        "--deferred-max-wait",
        type=float,
        default=DEFAULT_DEFERRED_MAX_WAIT_SECONDS,
        metavar="SECONDS",
        help=(
            "Maximum wait before an individual case's deferred retry. "
            f"Default: {DEFAULT_DEFERRED_MAX_WAIT_SECONDS:g}."
        ),
    )
    def deferred_attempts(value: str) -> int | None:
        if value.lower() in {"none", "null", "unbounded"}:
            return None
        try:
            parsed = int(value)
        except ValueError as error:
            raise argparse.ArgumentTypeError(
                "must be a positive integer or 'unbounded'"
            ) from error
        if parsed < 1:
            raise argparse.ArgumentTypeError(
                "must be a positive integer or 'unbounded'"
            )
        return parsed

    parser.add_argument(
        "--deferred-max-attempts",
        type=deferred_attempts,
        default=DEFAULT_DEFERRED_MAX_ATTEMPTS,
        metavar="COUNT|unbounded",
        help=(
            "Maximum deferred retries for one case before "
            "the case becomes terminal. The counter is persisted under the "
            "output root so restarts keep the limit. Use 'unbounded' to "
            "retry recoverable failures until stopped. "
            f"Default: {DEFAULT_DEFERRED_MAX_ATTEMPTS}."
        ),
    )

    parser.add_argument(
        "--api-key",
        dest="api_keys",
        action="append",
        default=None,
        help=(
            "Provider API key. Repeat this option to provide multiple keys. "
            "--workers is interpreted as workers per API key."
        ),
    )
    parser.add_argument(
        "--api-key-start",
        type=int,
        default=None,
        metavar="INDEX",
        help=(
            "First resolved API key to use (1-based, inclusive). Keys from "
            ".env are ordered by their numeric suffix."
        ),
    )
    parser.add_argument(
        "--api-key-end",
        type=int,
        default=None,
        metavar="INDEX",
        help=(
            "Last resolved API key to use (1-based, inclusive). Omit either "
            "range boundary to select through the beginning or end."
        ),
    )
    parser.add_argument("--url", default=None, help="LLM base URL overrides")
    parser.add_argument(
        "--request-timeout",
        type=float,
        default=DEFAULT_OPENAI_REQUEST_TIMEOUT_SECONDS,
        metavar="SECONDS",
        help=(
            "Per-request timeout for OpenAI-compatible providers. "
            f"Default: {DEFAULT_OPENAI_REQUEST_TIMEOUT_SECONDS:g}."
        ),
    )
    parser.add_argument("--no-json-mode", action="store_true", help="Disable strict JSON mode")

    return parser.parse_args(args_list)


def ingest_benchmark(
    *,
    adapter,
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
    runtime_options: Mapping[str, object] | None = None,
    output: IngestionOutput | None = None,
) -> CaseRunSummary:
    """Compose a benchmark adapter into a normalized ingestion run."""
    resolved = dict(runtime_options or {})
    configured_keys = resolved.get("api_keys")
    if isinstance(configured_keys, str):
        raise TypeError("api_keys must be a sequence of complete key strings.")
    api_keys = tuple(
        configured_keys
        or ((resolved["api_key"],) if resolved.get("api_key") else ())
    )
    deferred_max_attempts_raw = resolved.get(
        "deferred_max_attempts", DEFAULT_DEFERRED_MAX_ATTEMPTS
    )
    options = IngestionOptions(
        benchmark=adapter.name,
        dataset_path=dataset_path,
        output_root=output_root,
        split=selection.split,
        selection=selection,
        provider=provider,
        model=model,
        ingestion_mode=ingestion_mode,
        cache_mode=cache_mode,
        provider_attempts=provider_attempts,
        validation_attempts=validation_attempts,
        case_attempts=case_attempts,
        rendering_mode=resolved.get("rendering_mode"),
        api_keys=api_keys,
        workers=workers,
        retry_failed_cases_until_complete=bool(
            resolved.get("retry_failed_cases_until_complete", False)
        ),
        fallback_exhausted_extraction_to_empty=bool(
            resolved.get("fallback_exhausted_extraction_to_empty", False)
        ),
        deferred_initial_wait_seconds=float(
            resolved.get(
                "deferred_initial_wait_seconds",
                DEFAULT_DEFERRED_INITIAL_WAIT_SECONDS,
            )
        ),
        deferred_backoff_multiplier=float(
            resolved.get(
                "deferred_backoff_multiplier",
                DEFAULT_DEFERRED_BACKOFF_MULTIPLIER,
            )
        ),
        deferred_max_wait_seconds=float(
            resolved.get(
                "deferred_max_wait_seconds",
                DEFAULT_DEFERRED_MAX_WAIT_SECONDS,
            )
        ),
        deferred_max_attempts=(
            None
            if deferred_max_attempts_raw is None
            else int(deferred_max_attempts_raw)
        ),
        model_context_limit=int(resolved.get("model_context_limit", 65536)),
        model_output_limit=int(resolved.get("model_output_limit", 32768)),
    )
    resolved["_adapter"] = adapter
    return run_ingestion(options, resolved, output=output)


def run_ingestion(
    options: IngestionOptions,
    runtime_options: dict,
    *,
    output: IngestionOutput | None = None,
) -> CaseRunSummary:
    """Validates capabilities, bootstraps adapter, and dispatches to ingestion_runtime."""
    output = output or NullIngestionOutput()
    # 1. Early capability rejection
    caps = get_benchmark_capabilities(options.benchmark)
    if not caps.supports_production_ingestion:
        limitations_msg = f" Limitations: {', '.join(caps.limitations)}." if caps.limitations else ""
        raise ValueError(
            f"{options.benchmark.upper()} production ingestion is not enabled because speaker and "
            f"multimodal prompt rendering remain unresolved.{limitations_msg}"
        )

    profile_registry = build_builtin_ingestion_profile_registry()
    profile = profile_registry.get(options.benchmark)

    supported_modes = get_supported_ingestion_methods(options.benchmark)
    default_mode = get_default_ingestion_method(options.benchmark)
    mode = options.ingestion_mode or default_mode
    if not mode or mode not in supported_modes:
        raise ValueError(
            f"Requested ingestion mode '{mode}' is unsupported for benchmark '{options.benchmark}'. "
            f"Supported: {supported_modes}"
        )

    if mode == "four-pass":
        if options.model_context_limit is None:
            raise ValueError("model_context_limit is required for four-pass ingestion mode.")
        if options.model_output_limit is None:
            raise ValueError("model_output_limit is required for four-pass ingestion mode.")
    if options.provider.strip().lower() == "gemini" and len(options.api_keys) > 1:
        raise ValueError(
            "Multi-key ingestion is not supported for Gemini by the "
            "current client implementation."
        )

    # 2. Get builtin adapter
    adapter = runtime_options.get("_adapter") or get_builtin_adapter(
        options.benchmark
    )

    cases = adapter.load_cases(options.dataset_path, split=options.selection.split)
    selected_cases = select_cases(cases, options.selection)
    if not selected_cases:
        raise ValueError(
            "No benchmark cases matched the requested selection for "
            f"benchmark {adapter.name!r}."
        )

    if adapter.name != profile.benchmark:
        raise ValueError(
            f"Benchmark adapter {adapter.name!r} does not match the selected "
            f"ingestion profile {profile.benchmark!r}."
        )
    prepared = profile.prepare_ingestion(
        selected_cases,
        requested_rendering_mode=options.rendering_mode,
        artifact_name_for=adapter.output_case_name,
    )
    normalized_cases = prepared.cases
    source_identity = prepared.source_identity
    output.info(f"Rendering mode: {source_identity['rendering_mode']}")
    output.info(f"Input type: {source_identity['input_modality']}")

    four_pass_settings = FourPassIngestionSettings(
        provider=options.provider,
        model=options.model,
        cache_mode=options.cache_mode,
        provider_attempts=options.provider_attempts,
        validation_attempts=options.validation_attempts,
        model_context_limit=options.model_context_limit,
        model_output_limit=options.model_output_limit,
        source_identity=source_identity,
    )

    method_registry = IngestionMethodRegistry()
    method_registry.register(
        FourPassIngestionMethod(settings=four_pass_settings)
    )
    method = method_registry.get(mode)

    limiter = None
    if options.request_concurrency_initial_limit is not None:
        limiter = AdaptiveRequestLimiter(
            initial_limit=options.request_concurrency_initial_limit,
            max_limit=options.request_concurrency_max_limit,
            context_token_budget=options.request_context_token_budget,
            increase_after_successes=(
                options.request_concurrency_increase_after_successes
            ),
            decrease_cooldown_seconds=(
                options.request_concurrency_decrease_cooldown_seconds
            ),
        )

    publish_limiter_snapshot = getattr(output, "request_limiter_status", None)
    if not callable(publish_limiter_snapshot):
        publish_limiter_snapshot = None
    elif limiter is not None:
        publish_limiter_snapshot(limiter.snapshot())

    def create_client(api_key: str | None):
        try:
            from src.llm.factory import get_llm

            client = get_llm(
                options.provider,
                options.model,
                api_key=api_key,
                base_url=runtime_options.get("url"),
                json_mode=not runtime_options.get("no_json_mode", False),
                request_timeout_seconds=runtime_options.get(
                    "request_timeout_seconds",
                    DEFAULT_OPENAI_REQUEST_TIMEOUT_SECONDS,
                ),
            )
            return (
                LimitedLLMClient(
                    client,
                    limiter,
                    prompt_bytes_per_token=(
                        options.request_prompt_bytes_per_token
                    ),
                    on_snapshot=publish_limiter_snapshot,
                )
                if limiter is not None
                else client
            )
        except Exception:
            raise LLMClientCreationError(
                "Failed to create an LLM client for an ingestion worker."
            ) from None

    worker_llms = WorkerLLMClients(
        api_keys=options.api_keys,
        workers_per_key=options.workers,
        create_client=create_client,
    )
    deferred_config = DeferredRetryConfig(
        initial_wait_seconds=options.deferred_initial_wait_seconds,
        backoff_multiplier=options.deferred_backoff_multiplier,
        max_wait_seconds=options.deferred_max_wait_seconds,
        max_attempts=options.deferred_max_attempts,
    )
    run_config = IngestionRunConfig(
        source=adapter.name,
        cases=normalized_cases,
        output_root=options.output_root,
        workers_per_slot=options.workers,
        total_workers=worker_llms.total_workers,
        authentication_slot_count=worker_llms.authentication_slot_count,
        case_attempts=options.case_attempts,
        retry_failed_cases_until_complete=(
            options.retry_failed_cases_until_complete
        ),
        fallback_exhausted_extraction_to_empty=(
            options.fallback_exhausted_extraction_to_empty
        ),
        deferred_retry_config=deferred_config,
        create_worker_client=worker_llms.get,
        output=output,
        mark_case_dirty=runtime_options.get("_mark_case_dirty"),
    )
    return run_normalized_ingestion(run_config, method=method)


def main(args_list: Optional[Sequence[str]] = None) -> int:
    args = parse_ingestion_args(args_list)
    output = TerminalIngestionOutput()
    resolved_environment = dict(os.environ)
    load_environment_file(
        REPOSITORY_ROOT / ".env",
        environ=resolved_environment,
    )

    try:
        # Validation checks
        try:
            resolved_api_keys = (
                normalize_api_keys(args.api_keys)
                if args.api_keys is not None
                else environment_api_keys(
                    args.provider,
                    environ=resolved_environment,
                )
            )
            api_keys = select_api_key_range(
                resolved_api_keys,
                start=args.api_key_start,
                end=args.api_key_end,
            )
        except (TypeError, ValueError) as error:
            output.error(f"[Validation Error] {error}")
            return 1

        dataset_path = Path(args.dataset)
        if not dataset_path.exists():
            output.error(f"Dataset path not found: {dataset_path}")
            return 1

        if args.workers < 1:
            output.error(
                f"Workers count must be >= 1, requested: {args.workers}"
            )
            return 1

        if args.provider_attempts < 1 or args.validation_attempts < 1 or args.case_attempts < 1:
            output.error("Retry attempts must be >= 1")
            return 1
        if (
            not math.isfinite(args.request_timeout)
            or args.request_timeout <= 0
        ):
            output.error("Request timeout must be a positive finite number")
            return 1

        # Cache mode resolution
        if args.no_cache:
            cache_mode = CacheMode.DISABLED
        elif args.refresh_cache:
            cache_mode = CacheMode.REFRESH
        else:
            cache_mode = CacheMode.DEFAULT

        # Build options contracts
        selection = CaseSelection(
            split=args.split,
            start_index=args.start_index,
            end_index=args.end_index,
            limit=args.limit,
            case_ids=tuple(args.case_id),
        )

        # Resolve model defaults by provider instead of benchmark
        model = args.model
        if not model:
            from src.llm.factory import get_default_model
            model = get_default_model(args.provider)
            if not model:
                output.error(
                    f"Provider '{args.provider}' does not have a stable default "
                    "model. Please supply --model."
                )
                return 1

        options = IngestionOptions(
            benchmark=args.benchmark,
            dataset_path=dataset_path,
            output_root=Path(args.output_root),
            split=args.split,
            selection=selection,
            provider=args.provider,
            model=model,
            workers=args.workers,
            ingestion_mode=args.ingestion_mode,
            cache_mode=cache_mode,
            provider_attempts=args.provider_attempts,
            validation_attempts=args.validation_attempts,
            case_attempts=args.case_attempts,
            rendering_mode=args.rendering_mode,
            api_keys=api_keys,
            model_context_limit=args.model_context_limit,
            model_output_limit=args.model_output_limit,
            retry_failed_cases_until_complete=(
                args.retry_failed_cases_until_complete
            ),
            fallback_exhausted_extraction_to_empty=(
                args.fallback_exhausted_extraction_to_empty
            ),
            deferred_initial_wait_seconds=args.deferred_initial_wait,
            deferred_backoff_multiplier=(
                args.deferred_backoff_multiplier
            ),
            deferred_max_wait_seconds=args.deferred_max_wait,
            deferred_max_attempts=args.deferred_max_attempts,
        )

        runtime_options = {
            "api_key": options.api_key,
            "url": args.url,
            "no_json_mode": args.no_json_mode,
            "request_timeout_seconds": args.request_timeout,
        }

        summary = run_ingestion(
            options,
            runtime_options,
            output=output,
        )

        if summary.total_cases == 0:
            output.error(
                "[Validation Error] No benchmark cases were selected for ingestion."
            )
            return 1

        if summary.is_complete:
            return 0
        return 2

    except ValueError as e:
        output.error(f"[Validation Error] {e}")
        return 1
    except Exception as e:
        output.error(
            f"[Fatal Error] Ingestion failed: {e}",
            exception=e,
            include_traceback=True,
        )
        return 1
    finally:
        output.close()


if __name__ == "__main__":
    raise SystemExit(main())
