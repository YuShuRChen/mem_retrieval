#!/usr/bin/env python3
"""Portable YAML-driven supervisor for benchmark/model ingestion tasks."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, Sequence

import yaml
from urllib.parse import urlparse

try:
    from .progress_state import (
        TaskStatusStore,
        mark_process_exit,
        read_status,
        write_status_atomic,
    )
except ImportError:  # Direct script execution.
    from progress_state import (
        TaskStatusStore,
        mark_process_exit,
        read_status,
        write_status_atomic,
    )

HERE = Path(__file__).resolve().parent
REPOSITORY_ROOT = HERE.parents[1]
DEFAULT_STATE_ROOT = REPOSITORY_ROOT / "data" / "ingestion-state"
REPOSITORY_SYNC = HERE / "repository-sync.sh"
SEND_EMAIL = HERE / "send_email.py"
COMPONENT_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]*$")
TASK_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]*--[a-z0-9][a-z0-9_.-]*$")
WORKER_TERMINATION_TIMEOUT_SECONDS = 240
CHECKPOINT_TIMEOUT_SECONDS = 3600
CHECKPOINT_TERMINATION_TIMEOUT_SECONDS = 10
CHECKPOINT_KILL_REAP_TIMEOUT_SECONDS = 10


class RunConfigError(ValueError):
    """Raised when the declarative run configuration is unsafe or invalid."""


def credential_environment_prefix(
    provider: str, *, api_url: str | None = None
) -> str:
    """Return the credential namespace for one configured endpoint.

    Published ingestion corpora retain ``openai`` as their historical provider
    identity.  When those runs target the Nautilus gateway explicitly, their
    credentials still live under a distinct ``NAUTILUS_API_KEY`` namespace.
    """
    hostname = urlparse(api_url or "").hostname
    if provider == "openai" and hostname == "ellm.nrp-nautilus.io":
        return "NAUTILUS_API_KEY"
    return f"{provider.upper()}_API_KEY"


def credential_environment_names(
    provider: str,
    slot: int,
    *,
    api_url: str | None = None,
) -> tuple[str, ...]:
    """Return ordered credential names for one authentication slot.

    Slot 1 accepts the conventional unnumbered variable as a workstation
    convenience. Numbered variables remain authoritative and multi-key runs
    retain their existing explicit slot contract.
    """

    prefix = credential_environment_prefix(provider, api_url=api_url)
    numbered = f"{prefix}_{slot}"
    return (numbered, prefix) if slot == 1 else (numbered,)


@dataclass(frozen=True)
class TaskConfig:
    task_id: str
    benchmark: str
    ingestion_benchmark: str
    dataset: str
    limit: int
    benchmark_output_name: str
    provider: str
    model: str
    api_key_slots: tuple[int, ...]
    workers_per_key: int
    request_concurrency_initial_limit: int
    request_concurrency_max_limit: int
    request_context_token_budget: int
    request_prompt_bytes_per_token: float
    request_concurrency_increase_after_successes: int
    request_concurrency_decrease_cooldown_seconds: float
    context_limit: int
    output_limit: int
    output_relative_root: str
    provider_workers: int
    case_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class BenchmarkSourceConfig:
    type: str
    repository: str
    revision: str
    checkout_path: str


@dataclass(frozen=True)
class SelectedBenchmarkConfig:
    name: str
    ingestion_benchmark: str
    limit: int
    dataset: str
    dataset_relative_path: str
    output_name: str
    source: BenchmarkSourceConfig
    case_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class MatrixConfig:
    source_path: Path
    output_relative_base: str
    max_parallel_runs: int
    max_total_provider_workers: int | None
    benchmark_execution: str
    continue_after_benchmark_failure: bool
    checkpoint_interval_seconds: int
    progress_email_interval_seconds: int
    email_required: bool
    ingestion: Mapping[str, Any]
    selected_benchmarks: tuple[SelectedBenchmarkConfig, ...]
    tasks: tuple[TaskConfig, ...]


@dataclass
class ProcessRecord:
    task: TaskConfig
    process: subprocess.Popen[bytes]
    status_file: Path
    log_handle: Any


def _mapping(value: object, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise RunConfigError(f"{name} must be a mapping")
    return value


def _exact_keys(value: Mapping[str, Any], name: str, expected: set[str]) -> None:
    actual = set(value)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise RunConfigError(
            f"{name} keys do not match the schema; missing={missing}, extra={extra}"
        )


def _string(value: object, name: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise RunConfigError(f"{name} must be a string")
    cleaned = value.strip()
    if not cleaned and not allow_empty:
        raise RunConfigError(f"{name} must not be empty")
    return cleaned


def _positive_int(value: object, name: str) -> int:
    if type(value) is not int or value < 1:
        raise RunConfigError(f"{name} must be a positive integer")
    return value


def _optional_positive_int(value: object, name: str) -> int | None:
    if value is None:
        return None
    return _positive_int(value, name)


def _positive_float(value: object, name: str) -> float:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(float(value))
        or value <= 0
    ):
        raise RunConfigError(f"{name} must be a positive number")
    return float(value)


def _at_least_one_float(value: object, name: str) -> float:
    parsed = _positive_float(value, name)
    if parsed < 1:
        raise RunConfigError(f"{name} must be at least one")
    return parsed


def _boolean(value: object, name: str) -> bool:
    if type(value) is not bool:
        raise RunConfigError(f"{name} must be a boolean")
    return value


def _safe_relative_path(
        value: object,
        name: str,
        *,
        allow_empty: bool = False,
) -> str:
    cleaned = _string(value, name, allow_empty=allow_empty)
    if not cleaned:
        return ""
    path = PurePosixPath(cleaned)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise RunConfigError(f"{name} must be a safe relative path")
    return path.as_posix()


def _component_id(value: object, name: str) -> str:
    cleaned = _string(value, name)
    if not COMPONENT_ID_RE.fullmatch(cleaned):
        raise RunConfigError(
            f"{name} must contain only lowercase letters, digits, dots, "
            "underscores, or hyphens and must start with a letter or digit"
        )
    return cleaned


def _output_relative_root(
        base: str,
        benchmark_output: str,
        provider: str,
        model: str,
) -> str:
    parts = [part for part in (base, benchmark_output, provider, model) if part]
    return PurePosixPath(*parts).as_posix()


def load_run_config(path: Path) -> MatrixConfig:
    """Load, strictly validate, and expand the benchmark/model matrix."""

    if not isinstance(path, Path):
        raise TypeError("config path must be a pathlib.Path")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise RunConfigError(f"Could not load {path}: {error}") from error
    root = _mapping(raw, "config")
    _exact_keys(
        root,
        "config",
        {
            "version",
            "run",
            "selection",
            "ingestion",
            "benchmark_catalog",
            "provider_catalog",
            "model_catalog",
        },
    )
    if root["version"] != 7:
        raise RunConfigError("config.version must be exactly 7")

    run = _mapping(root["run"], "run")
    _exact_keys(
        run,
        "run",
        {
            "output_relative_base",
            "max_parallel_runs",
            "max_total_provider_workers",
            "benchmark_execution",
            "continue_after_benchmark_failure",
            "checkpoint_interval_seconds",
            "progress_email_interval_seconds",
            "email_required",
        },
    )
    output_relative_base = _safe_relative_path(
        run["output_relative_base"],
        "run.output_relative_base",
        allow_empty=True,
    )
    max_parallel_runs = _positive_int(run["max_parallel_runs"], "run.max_parallel_runs")
    max_total_workers = _optional_positive_int(
        run["max_total_provider_workers"],
        "run.max_total_provider_workers",
    )
    if run["benchmark_execution"] != "per_model_sequential" or not isinstance(
        run["benchmark_execution"], str
    ):
        raise RunConfigError(
            "run.benchmark_execution must be exactly per_model_sequential"
        )
    benchmark_execution = "per_model_sequential"
    continue_after_benchmark_failure = _boolean(
        run["continue_after_benchmark_failure"],
        "run.continue_after_benchmark_failure",
    )
    checkpoint_interval = _positive_int(
        run["checkpoint_interval_seconds"],
        "run.checkpoint_interval_seconds",
    )
    email_interval = _positive_int(
        run["progress_email_interval_seconds"],
        "run.progress_email_interval_seconds",
    )
    email_required = _boolean(run["email_required"], "run.email_required")

    ingestion = _mapping(root["ingestion"], "ingestion")
    _exact_keys(
        ingestion,
        "ingestion",
        {
            "mode",
            "provider_attempts",
            "validation_attempts",
            "case_attempts",
            "deferred_max_attempts",
            "request_timeout_seconds",
            "retry_failed_cases_until_complete",
            "fallback_exhausted_extraction_to_empty",
        },
    )
    resolved_ingestion: dict[str, Any] = {
        "mode": _string(ingestion["mode"], "ingestion.mode"),
        "provider_attempts": _positive_int(
            ingestion["provider_attempts"], "ingestion.provider_attempts"
        ),
        "validation_attempts": _positive_int(
            ingestion["validation_attempts"], "ingestion.validation_attempts"
        ),
        "case_attempts": _positive_int(
            ingestion["case_attempts"], "ingestion.case_attempts"
        ),
        "deferred_max_attempts": _optional_positive_int(
            ingestion["deferred_max_attempts"], "ingestion.deferred_max_attempts"
        ),
        "request_timeout_seconds": _positive_int(
            ingestion["request_timeout_seconds"], "ingestion.request_timeout_seconds"
        ),
        "retry_failed_cases_until_complete": _boolean(
            ingestion["retry_failed_cases_until_complete"],
            "ingestion.retry_failed_cases_until_complete",
        ),
        "fallback_exhausted_extraction_to_empty": _boolean(
            ingestion["fallback_exhausted_extraction_to_empty"],
            "ingestion.fallback_exhausted_extraction_to_empty",
        ),
    }
    if resolved_ingestion["mode"] != "four-pass":
        raise RunConfigError("The ingestion matrix runner currently requires mode: four-pass")
    if (
        resolved_ingestion["deferred_max_attempts"] is None
        and not resolved_ingestion["retry_failed_cases_until_complete"]
    ):
        raise RunConfigError(
            "ingestion.deferred_max_attempts may be null only when "
            "ingestion.retry_failed_cases_until_complete is true"
        )

    selection = _mapping(root["selection"], "selection")
    _exact_keys(selection, "selection", {"benchmarks", "models"})
    selected_benchmarks_raw = selection["benchmarks"]
    selected_models_raw = selection["models"]
    if not isinstance(selected_benchmarks_raw, list) or not selected_benchmarks_raw:
        raise RunConfigError("selection.benchmarks must be a non-empty list")
    if not isinstance(selected_models_raw, list) or not selected_models_raw:
        raise RunConfigError("selection.models must be a non-empty list")

    benchmark_catalog_raw = _mapping(
        root["benchmark_catalog"],
        "benchmark_catalog",
    )
    if not benchmark_catalog_raw:
        raise RunConfigError("benchmark_catalog must not be empty")
    benchmark_catalog: dict[str, dict[str, Any]] = {}
    checkout_paths: set[str] = set()
    for raw_name, item in benchmark_catalog_raw.items():
        name = _component_id(raw_name, "benchmark_catalog name")
        benchmark = _mapping(item, f"benchmark_catalog.{name}")
        required_benchmark_keys = {"source", "dataset", "output_name"}
        allowed_benchmark_keys = required_benchmark_keys | {"adapter"}
        missing_benchmark_keys = required_benchmark_keys - set(benchmark)
        unexpected_benchmark_keys = set(benchmark) - allowed_benchmark_keys
        if missing_benchmark_keys or unexpected_benchmark_keys:
            raise RunConfigError(
                f"benchmark_catalog.{name} has invalid keys; "
                f"missing={sorted(missing_benchmark_keys)}, "
                f"unexpected={sorted(unexpected_benchmark_keys)}"
            )
        source = _mapping(
            benchmark["source"],
            f"benchmark_catalog.{name}.source",
        )
        _exact_keys(
            source,
            f"benchmark_catalog.{name}.source",
            {"type", "repository", "revision", "checkout_path"},
        )
        source_type = _string(
            source["type"],
            f"benchmark_catalog.{name}.source.type",
        )
        if source_type not in {"git", "huggingface"}:
            raise RunConfigError(
                f"benchmark_catalog.{name}.source.type must be git or huggingface"
            )
        checkout_path = _safe_relative_path(
            source["checkout_path"],
            f"benchmark_catalog.{name}.source.checkout_path",
        )
        if checkout_path in checkout_paths:
            raise RunConfigError(
                f"Duplicate benchmark checkout path: {checkout_path}"
            )
        checkout_paths.add(checkout_path)
        dataset_relative_path = _safe_relative_path(
            benchmark["dataset"],
            f"benchmark_catalog.{name}.dataset",
        )
        benchmark_catalog[name] = {
            "name": name,
            "ingestion_benchmark": _component_id(
                benchmark.get("adapter", name),
                f"benchmark_catalog.{name}.adapter",
            ),
            "source": BenchmarkSourceConfig(
                type=source_type,
                repository=_string(
                    source["repository"],
                    f"benchmark_catalog.{name}.source.repository",
                ),
                revision=_string(
                    source["revision"],
                    f"benchmark_catalog.{name}.source.revision",
                ),
                checkout_path=checkout_path,
            ),
            "dataset_relative_path": dataset_relative_path,
            "dataset": PurePosixPath(
                checkout_path,
                dataset_relative_path,
            ).as_posix(),
            "output_name": _safe_relative_path(
                benchmark["output_name"],
                f"benchmark_catalog.{name}.output_name",
            ),
        }

    selected_benchmarks: list[SelectedBenchmarkConfig] = []
    selected_benchmark_names: set[str] = set()
    for index, item in enumerate(selected_benchmarks_raw):
        selected = _mapping(item, f"selection.benchmarks[{index}]")
        allowed_selection_keys = {"name", "limit", "case_ids"}
        unexpected_selection_keys = set(selected) - allowed_selection_keys
        if "name" not in selected or unexpected_selection_keys:
            raise RunConfigError(
                f"selection.benchmarks[{index}] has invalid keys; "
                f"missing={[] if 'name' in selected else ['name']}, "
                f"unexpected={sorted(unexpected_selection_keys)}"
            )
        name = _component_id(
            selected["name"],
            f"selection.benchmarks[{index}].name",
        )
        if name in selected_benchmark_names:
            raise RunConfigError(f"Duplicate selected benchmark: {name}")
        if name not in benchmark_catalog:
            raise RunConfigError(f"Selected benchmark is not in the catalog: {name}")
        selected_benchmark_names.add(name)
        catalog_entry = benchmark_catalog[name]
        raw_case_ids = selected.get("case_ids", [])
        if not isinstance(raw_case_ids, list):
            raise RunConfigError(
                f"selection.benchmarks[{index}].case_ids must be a list"
            )
        case_ids = tuple(
            _string(
                case_id,
                f"selection.benchmarks[{index}].case_ids",
            )
            for case_id in raw_case_ids
        )
        if len(case_ids) != len(set(case_ids)):
            raise RunConfigError(
                f"selection.benchmarks[{index}].case_ids must be unique"
            )
        if case_ids and "limit" in selected:
            raise RunConfigError(
                f"selection.benchmarks[{index}] must use either limit or "
                "case_ids, not both"
            )
        if not case_ids and "limit" not in selected:
            raise RunConfigError(
                f"selection.benchmarks[{index}] requires limit or case_ids"
            )
        selected_limit = (
            len(case_ids)
            if case_ids
            else _positive_int(
                selected["limit"],
                f"selection.benchmarks[{index}].limit",
            )
        )
        selected_benchmarks.append(
            SelectedBenchmarkConfig(
                name=name,
                ingestion_benchmark=benchmark_catalog[name]["ingestion_benchmark"],
                limit=selected_limit,
                dataset=catalog_entry["dataset"],
                dataset_relative_path=catalog_entry["dataset_relative_path"],
                output_name=catalog_entry["output_name"],
                source=catalog_entry["source"],
                case_ids=case_ids,
            )
        )

    provider_catalog_raw = _mapping(root["provider_catalog"], "provider_catalog")
    if not provider_catalog_raw:
        raise RunConfigError("provider_catalog must not be empty")
    provider_catalog: dict[str, tuple[int, ...]] = {}
    for raw_name, item in provider_catalog_raw.items():
        provider = _component_id(raw_name, "provider_catalog name")
        provider_config = _mapping(item, f"provider_catalog.{provider}")
        _exact_keys(
            provider_config,
            f"provider_catalog.{provider}",
            {"api_key_slots"},
        )
        slots_raw = provider_config["api_key_slots"]
        if not isinstance(slots_raw, list) or not slots_raw:
            raise RunConfigError(
                f"provider_catalog.{provider}.api_key_slots must be a non-empty list"
            )
        slots = tuple(
            _positive_int(slot, f"provider_catalog.{provider}.api_key_slots")
            for slot in slots_raw
        )
        if len(set(slots)) != len(slots) or tuple(sorted(slots)) != slots:
            raise RunConfigError(
                f"provider_catalog.{provider}.api_key_slots must be unique and ascending"
            )
        provider_catalog[provider] = slots

    model_catalog_raw = _mapping(root["model_catalog"], "model_catalog")
    if not model_catalog_raw:
        raise RunConfigError("model_catalog must not be empty")
    model_catalog: dict[str, dict[str, Any]] = {}
    for raw_name, item in model_catalog_raw.items():
        name = _component_id(raw_name, "model_catalog name")
        model = _mapping(item, f"model_catalog.{name}")
        _exact_keys(
            model,
            f"model_catalog.{name}",
            {
                "provider",
                "api_key_slots",
                "workers_per_key",
                "request_limiter",
                "context_limit",
                "output_limit",
            },
        )
        provider = _component_id(
            model["provider"],
            f"model_catalog.{name}.provider",
        )
        if provider not in provider_catalog:
            raise RunConfigError(
                f"model_catalog.{name}.provider is not defined in provider_catalog: {provider}"
            )
        slots_raw = model["api_key_slots"]
        if not isinstance(slots_raw, list) or not slots_raw:
            raise RunConfigError(
                f"model_catalog.{name}.api_key_slots must be a non-empty list"
            )
        slots = tuple(
            _positive_int(slot, f"model_catalog.{name}.api_key_slots")
            for slot in slots_raw
        )
        if len(set(slots)) != len(slots) or tuple(sorted(slots)) != slots:
            raise RunConfigError(
                f"model_catalog.{name}.api_key_slots must be unique and ascending"
            )
        unknown_slots = sorted(set(slots) - set(provider_catalog[provider]))
        if unknown_slots:
            raise RunConfigError(
                f"model_catalog.{name}.api_key_slots are not configured for "
                f"provider {provider}: {unknown_slots}"
            )
        workers_per_key = _positive_int(
            model["workers_per_key"],
            f"model_catalog.{name}.workers_per_key",
        )
        provider_workers = len(slots) * workers_per_key
        limiter = _mapping(
            model["request_limiter"],
            f"model_catalog.{name}.request_limiter",
        )
        _exact_keys(
            limiter,
            f"model_catalog.{name}.request_limiter",
            {
                "initial_limit",
                "max_limit",
                "context_token_budget",
                "prompt_bytes_per_token",
                "increase_after_successes",
                "decrease_cooldown_seconds",
            },
        )
        initial_limit = _positive_int(
            limiter["initial_limit"],
            f"model_catalog.{name}.request_limiter.initial_limit",
        )
        max_limit = _positive_int(
            limiter["max_limit"],
            f"model_catalog.{name}.request_limiter.max_limit",
        )
        if initial_limit > max_limit:
            raise RunConfigError(
                f"model_catalog.{name}.request_limiter.initial_limit must not "
                "exceed max_limit"
            )
        if max_limit > provider_workers:
            raise RunConfigError(
                f"model_catalog.{name}.request_limiter.max_limit {max_limit} "
                f"exceeds configured workers {provider_workers}"
            )
        model_catalog[name] = {
            "name": name,
            "provider": provider,
            "api_key_slots": slots,
            "workers_per_key": workers_per_key,
            "request_concurrency_initial_limit": initial_limit,
            "request_concurrency_max_limit": max_limit,
            "request_context_token_budget": _positive_int(
                limiter["context_token_budget"],
                f"model_catalog.{name}.request_limiter.context_token_budget",
            ),
            "request_prompt_bytes_per_token": _at_least_one_float(
                limiter["prompt_bytes_per_token"],
                f"model_catalog.{name}.request_limiter.prompt_bytes_per_token",
            ),
            "request_concurrency_increase_after_successes": _positive_int(
                limiter["increase_after_successes"],
                f"model_catalog.{name}.request_limiter.increase_after_successes",
            ),
            "request_concurrency_decrease_cooldown_seconds": _positive_float(
                limiter["decrease_cooldown_seconds"],
                f"model_catalog.{name}.request_limiter.decrease_cooldown_seconds",
            ),
            "context_limit": _positive_int(
                model["context_limit"],
                f"model_catalog.{name}.context_limit",
            ),
            "output_limit": _positive_int(
                model["output_limit"],
                f"model_catalog.{name}.output_limit",
            ),
            "provider_workers": provider_workers,
        }

    selected_models: list[dict[str, Any]] = []
    selected_model_names: set[str] = set()
    for index, raw_name in enumerate(selected_models_raw):
        name = _component_id(raw_name, f"selection.models[{index}]")
        if name in selected_model_names:
            raise RunConfigError(f"Duplicate selected model: {name}")
        if name not in model_catalog:
            raise RunConfigError(f"Selected model is not in the catalog: {name}")
        selected_model_names.add(name)
        selected_model = model_catalog[name]
        provider = selected_model["provider"]
        if (
            max_total_workers is not None
            and selected_model["provider_workers"] > max_total_workers
        ):
            raise RunConfigError(
                f"Model {name} alone requires "
                f"{selected_model['provider_workers']} provider workers, "
                f"above the global limit {max_total_workers}"
            )
        selected_models.append(selected_model)

    tasks: list[TaskConfig] = []
    output_paths: set[str] = set()
    for benchmark in selected_benchmarks:
        for model in selected_models:
            task_id = f"{benchmark.name}--{model['name']}"
            if not TASK_ID_RE.fullmatch(task_id):
                raise RunConfigError(f"Unsafe task identifier: {task_id}")
            output_relative_root = _output_relative_root(
                output_relative_base,
                benchmark.output_name,
                model["provider"],
                model["name"],
            )
            if output_relative_root in output_paths:
                raise RunConfigError(f"Duplicate task output path: {output_relative_root}")
            output_paths.add(output_relative_root)
            tasks.append(
                TaskConfig(
                    task_id=task_id,
                    benchmark=benchmark.name,
                    ingestion_benchmark=benchmark.ingestion_benchmark,
                    dataset=benchmark.dataset,
                    limit=benchmark.limit,
                    benchmark_output_name=benchmark.output_name,
                    provider=model["provider"],
                    model=model["name"],
                    api_key_slots=model["api_key_slots"],
                    workers_per_key=model["workers_per_key"],
                    request_concurrency_initial_limit=(
                        model["request_concurrency_initial_limit"]
                    ),
                    request_concurrency_max_limit=(
                        model["request_concurrency_max_limit"]
                    ),
                    request_context_token_budget=(
                        model["request_context_token_budget"]
                    ),
                    request_prompt_bytes_per_token=(
                        model["request_prompt_bytes_per_token"]
                    ),
                    request_concurrency_increase_after_successes=(
                        model["request_concurrency_increase_after_successes"]
                    ),
                    request_concurrency_decrease_cooldown_seconds=(
                        model["request_concurrency_decrease_cooldown_seconds"]
                    ),
                    context_limit=model["context_limit"],
                    output_limit=model["output_limit"],
                    output_relative_root=output_relative_root,
                    provider_workers=model["provider_workers"],
                    case_ids=benchmark.case_ids,
                )
            )

    return MatrixConfig(
        source_path=path,
        output_relative_base=output_relative_base,
        max_parallel_runs=max_parallel_runs,
        max_total_provider_workers=max_total_workers,
        benchmark_execution=benchmark_execution,
        continue_after_benchmark_failure=continue_after_benchmark_failure,
        checkpoint_interval_seconds=checkpoint_interval,
        progress_email_interval_seconds=email_interval,
        email_required=email_required,
        ingestion=resolved_ingestion,
        selected_benchmarks=tuple(selected_benchmarks),
        tasks=tuple(tasks),
    )


def make_run_id(*, now: datetime | None = None, pod_name: str | None = None) -> str:
    current = now or datetime.now(timezone.utc)
    timestamp = current.strftime("%Y%m%dT%H%M%SZ")
    identity = pod_name or os.environ.get("POD_UID") or os.environ.get("POD_NAME") or "local"
    safe_identity = re.sub(r"[^A-Za-z0-9_.-]+", "-", identity).strip("-") or "local"
    return f"{timestamp}-{safe_identity}"


def estimated_peak_provider_workers(config: MatrixConfig) -> int:
    """Return the uncapped peak with at most one task per model."""

    workers = sorted(
        {task.model: task.provider_workers for task in config.tasks}.values(),
        reverse=True,
    )
    return sum(workers[: config.max_parallel_runs])


def render_validation_summary(config: MatrixConfig) -> str:
    benchmark_count = len(config.selected_benchmarks)
    model_count = (
        len(config.tasks) // benchmark_count if benchmark_count else 0
    )
    benchmark_label = "benchmark" if benchmark_count == 1 else "benchmarks"
    peak = estimated_peak_provider_workers(config)
    lines = [
        f"Validated {len(config.tasks)} task(s).",
        f"Selected tasks: {model_count} models per benchmark, "
        f"{benchmark_count} {benchmark_label}",
    ]
    if config.max_total_provider_workers is None:
        lines.extend(
            (
                f"Estimated peak provider workers: {peak}",
                "Global provider-worker cap: disabled",
            )
        )
    else:
        lines.extend(
            (
                f"Estimated uncapped peak provider workers: {peak}",
                "Global provider-worker cap: "
                f"{config.max_total_provider_workers}",
            )
        )
    lines.append(f"Benchmark execution: {config.benchmark_execution}")
    return "\n".join(lines)


def write_resolved_config(
        path: Path,
        *,
        config: MatrixConfig,
        run_id: str,
        data_repo_root: Path,
) -> None:
    selected_benchmark_payloads = []
    for benchmark in config.selected_benchmarks:
        item = asdict(benchmark)
        if not item.get("case_ids"):
            item.pop("case_ids", None)
        selected_benchmark_payloads.append(item)
    task_payloads = []
    for task in config.tasks:
        item = asdict(task)
        if not item.get("case_ids"):
            item.pop("case_ids", None)
        task_payloads.append(item)
    payload = {
        "schema_version": 1,
        "run_id": run_id,
        "data_repo_root": str(data_repo_root),
        "run": {
            "output_relative_base": config.output_relative_base,
            "max_parallel_runs": config.max_parallel_runs,
            "max_total_provider_workers": config.max_total_provider_workers,
            "benchmark_execution": config.benchmark_execution,
            "continue_after_benchmark_failure": (
                config.continue_after_benchmark_failure
            ),
            "checkpoint_interval_seconds": config.checkpoint_interval_seconds,
            "progress_email_interval_seconds": config.progress_email_interval_seconds,
            "email_required": config.email_required,
        },
        "ingestion": dict(config.ingestion),
        "selected_benchmarks": selected_benchmark_payloads,
        "tasks": task_payloads,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def load_resolved_task(path: Path, task_id: str) -> tuple[dict[str, Any], TaskConfig]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise RunConfigError("Resolved config has an unsupported schema")
    matches = [task for task in payload.get("tasks", []) if task.get("task_id") == task_id]
    if len(matches) != 1:
        raise RunConfigError(f"Resolved task {task_id!r} was not found exactly once")
    task = dict(matches[0])
    task["api_key_slots"] = tuple(task["api_key_slots"])
    task["case_ids"] = tuple(task.get("case_ids", ()))
    return payload, TaskConfig(**task)


def render_dashboard(
        *,
        run_id: str,
        started_at: str,
        status_files: Sequence[Path],
        dataset_repo: str,
        current_benchmark: str | None,
        benchmark_position: int,
        benchmark_count: int,
        benchmark_status: str,
        allocated_provider_workers: int,
        busy_case_workers: int,
        active_provider_requests: int,
        provider_worker_cap: int | None,
        benchmark_results: Sequence[Mapping[str, Any]],
) -> str:
    cap_label = (
        "disabled" if provider_worker_cap is None else str(provider_worker_cap)
    )
    lines = [
        "Ingestion matrix status at "
        f"{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}",
        f"Run ID: {run_id}",
        f"Started at: {started_at}",
        "Pod: "
        f"{os.environ.get('POD_NAMESPACE', 'unknown')}/"
        f"{os.environ.get('POD_NAME', 'unknown')}",
        f"Current benchmark: {current_benchmark or 'none'}",
        f"Benchmark position: {benchmark_position}/{benchmark_count}",
        f"Benchmark status: {benchmark_status}",
        f"Allocated provider workers: {allocated_provider_workers}",
        f"Busy case workers: {busy_case_workers}",
        f"Active provider requests: {active_provider_requests}",
        f"Global provider-worker cap: {cap_label}",
        "",
        "TASK                         STATUS       SELECTED STARTED "
        "SUCCEEDED FAILED IN_PROGRESS DEFERRED FINISHED",
        "---------------------------- ------------ -------- ------- "
        "--------- ------ ----------- -------- --------",
    ]
    active_worker_rows: list[tuple[str, str, str]] = []
    limiter_rows: list[tuple[str, str, str, str]] = []
    for path in status_files:
        try:
            status = read_status(path)
        except FileNotFoundError:
            lines.append(f"{path.stem:<28} {'pending':<12}")
            continue
        except (OSError, ValueError, json.JSONDecodeError) as error:
            lines.append(f"{path.stem:<28} UNAVAILABLE  ({error})")
            continue
        lines.append(
            f"{status['task_id']:<28} {status['status']:<12} "
            f"{status['selected']:<8} {status['started']:<7} "
            f"{status['succeeded']:<9} {status['failed']:<6} "
            f"{status['in_progress']:<11} {status['deferred']:<8} "
            f"{status['finished']:<8}"
        )
        needs_intervention = status.get("needs_intervention", 0)
        if type(needs_intervention) is int and needs_intervention > 0:
            case_ids = status.get("needs_intervention_case_ids", [])
            rendered_ids = (
                ", ".join(str(case_id) for case_id in case_ids)
                if isinstance(case_ids, list)
                else "unavailable"
            )
            lines.append(
                f"  needs intervention: {needs_intervention} case(s)"
                f" ({rendered_ids})"
            )
        task_id = str(status["task_id"])
        active_workers = status.get("active_workers")
        if isinstance(active_workers, list):
            for worker in active_workers:
                if not isinstance(worker, Mapping):
                    continue
                worker_id = worker.get("worker_id")
                detail = worker.get("detail")
                if type(worker_id) is not int or not isinstance(detail, str):
                    continue
                active_worker_rows.append(
                    (task_id, str(worker_id), " ".join(detail.splitlines()))
                )
        limiter = status.get("request_limiter")
        if isinstance(limiter, Mapping):
            current_limit = limiter.get("current_limit")
            max_limit = limiter.get("max_limit")
            active_requests = limiter.get("active_requests")
            active_context_tokens = limiter.get("active_context_tokens")
            context_token_budget = limiter.get("context_token_budget")
            if all(
                type(value) is int
                for value in (
                    current_limit,
                    max_limit,
                    active_requests,
                    active_context_tokens,
                    context_token_budget,
                )
            ):
                limiter_rows.append(
                    (
                        task_id,
                        f"{current_limit}/{max_limit}",
                        str(active_requests),
                        (
                            f"{active_context_tokens}/{context_token_budget} "
                            f"({limiter.get('last_adjustment') or 'steady'})"
                        ),
                    )
                )
        if status.get("error"):
            lines.append(f"  error: {status['error']}")
    if active_worker_rows:
        lines.extend(
            (
                "",
                "Active case details:",
                "TASK                         WORKER DETAIL",
                "---------------------------- ------ ------",
            )
        )
        lines.extend(
            f"{task_id:<28} {worker_id:>6} {detail}"
            for task_id, worker_id, detail in active_worker_rows
        )
    if limiter_rows:
        lines.extend(
            (
                "",
                "Request limiter details:",
                "TASK                         LIMIT    ACTIVE CONTEXT TOKENS",
                "---------------------------- -------- ------ --------------",
            )
        )
        lines.extend(
            f"{task_id:<28} {limit:<8} {active:>6} {context_tokens}"
            for task_id, limit, active, context_tokens in limiter_rows
        )
    if benchmark_results:
        lines.extend(("", "Benchmark results:"))
        for result in benchmark_results:
            lines.append(
                f"{result['benchmark']}: {result['status']}, "
                f"{result['succeeded']} succeeded, "
                f"{result['failed']} failed"
            )
    lines.extend(("", f"Hugging Face: https://huggingface.co/datasets/{dataset_repo}"))
    return "\n".join(lines)


class MatrixSupervisor:
    def __init__(self, config: MatrixConfig, *, config_path: Path) -> None:
        self.config = config
        self.config_path = config_path
        self.started_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        self.run_id = make_run_id()
        self.data_repo_root = Path(
            os.environ.get(
                "DATA_REPO_ROOT",
                str(REPOSITORY_ROOT / "data" / "four_pass_ingestion"),
            )
        )
        runs_root = Path(
            os.environ.get("INGESTION_RUNS_ROOT", str(DEFAULT_STATE_ROOT / "runs"))
        )
        self.run_dir = runs_root / self.run_id
        self.status_dir = self.run_dir / "status"
        self.log_dir = self.run_dir / "logs"
        self.resolved_config_path = self.run_dir / "resolved-config.json"
        self.supervisor_status_path = self.run_dir / "supervisor-status.json"
        self.benchmark_names = tuple(
            benchmark.name for benchmark in config.selected_benchmarks
        )
        self.model_names = tuple(dict.fromkeys(task.model for task in config.tasks))
        # A model processes selected benchmarks in order. Different models do
        # not wait at a shared benchmark barrier.
        self.pending_by_model: dict[str, list[TaskConfig]] = {
            model: [task for task in config.tasks if task.model == model]
            for model in self.model_names
        }
        self.active: dict[str, ProcessRecord] = {}
        self.finished: dict[str, int | None] = {}
        self.termination_requested = False
        self.termination_deadline: float | None = None
        self.force_kill_sent = False
        self._checkpoint_process: subprocess.Popen[Any] | None = None
        self._checkpoint_phase: str | None = None
        self._checkpoint_started_at: float | None = None
        self._checkpoint_last_status = "not_started"
        self._checkpoint_last_success_at: str | None = None
        self.progress_email_failed = False
        self.periodic_checkpoint_failed = False

    def log(self, message: str) -> None:
        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        print(f"{timestamp} [SUPERVISOR] {message}", flush=True)

    def request_termination(self, signum: int, _frame: object) -> None:
        self.termination_requested = True
        if self.termination_deadline is None:
            self.termination_deadline = (
                    time.monotonic() + WORKER_TERMINATION_TIMEOUT_SECONDS
            )
        self.log(f"Received signal {signum}; terminating active workers.")
        self._terminate_checkpoint_process(signal.SIGTERM)
        for record in self.active.values():
            try:
                os.killpg(record.process.pid, signal.SIGTERM)
            except ProcessLookupError:
                continue

    def _terminate_checkpoint_process(self, termination_signal: int) -> None:
        """Terminate the isolated checkpoint process group, if one is live."""

        process = self._checkpoint_process
        if process is None or process.poll() is not None:
            return
        try:
            os.killpg(process.pid, termination_signal)
        except ProcessLookupError:
            return

    def _enforce_termination_deadline(self) -> None:
        if (
                not self.termination_requested
                or self.termination_deadline is None
                or self.force_kill_sent
                or time.monotonic() < self.termination_deadline
        ):
            return
        self.force_kill_sent = True
        self.log("Worker termination deadline expired; killing process groups.")
        for record in self.active.values():
            try:
                os.killpg(record.process.pid, signal.SIGKILL)
            except ProcessLookupError:
                continue

    def _status_file(self, task: TaskConfig) -> Path:
        return self.status_dir / f"{task.task_id}.json"

    @property
    def current_benchmark(self) -> str | None:
        candidates = [record.task.benchmark for record in self.active.values()]
        candidates.extend(
            pending[0].benchmark
            for pending in self.pending_by_model.values()
            if pending
        )
        if not candidates:
            return None
        return min(candidates, key=self.benchmark_names.index)

    def _pending_tasks(self) -> list[TaskConfig]:
        active_models = {record.task.model for record in self.active.values()}
        return [
            pending[0]
            for model, pending in self.pending_by_model.items()
            if pending and model not in active_models
        ]

    def _has_pending_tasks(self) -> bool:
        return any(self.pending_by_model.values())

    def _allocated_provider_workers(self) -> int:
        return sum(
            record.task.provider_workers for record in self.active.values()
        )

    def _busy_case_workers(self) -> int:
        """Return workers currently processing a case from task status files."""

        busy = 0
        for record in self.active.values():
            try:
                in_progress = read_status(record.status_file).get("in_progress", 0)
            except (FileNotFoundError, OSError, ValueError, json.JSONDecodeError):
                continue
            if type(in_progress) is int:
                busy += min(max(in_progress, 0), record.task.provider_workers)
        return busy

    def _active_provider_requests(self) -> int:
        """Return live API requests reported by each task's shared limiter."""

        active = 0
        for record in self.active.values():
            try:
                limiter = read_status(record.status_file).get("request_limiter")
            except (FileNotFoundError, OSError, ValueError, json.JSONDecodeError):
                continue
            if not isinstance(limiter, dict):
                continue
            requests = limiter.get("active_requests")
            if type(requests) is int:
                active += min(max(requests, 0), record.task.provider_workers)
        return active

    def _benchmark_results(self) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for benchmark in self.benchmark_names:
            tasks = [
                task for task in self.config.tasks if task.benchmark == benchmark
            ]
            statuses: list[str] = []
            for task in tasks:
                try:
                    statuses.append(read_status(self._status_file(task))["status"])
                except (FileNotFoundError, OSError, ValueError, json.JSONDecodeError):
                    continue
            succeeded = statuses.count("succeeded")
            failed = statuses.count("failed") + statuses.count("terminated")
            if statuses and len(statuses) == len(tasks) and all(
                status == "not_run" for status in statuses
            ):
                status = "not_run"
            elif len(statuses) == len(tasks) and all(
                item in {"succeeded", "failed", "terminated", "not_run"}
                for item in statuses
            ):
                status = "completed"
            elif not statuses or all(item == "not_run" for item in statuses):
                # A failed model may have its future task marked not_run while
                # peer models have not reached this benchmark yet.  That is
                # still pending work, not an active benchmark.
                status = "pending"
            else:
                status = "running"
            results.append(
                {
                    "benchmark": benchmark,
                    "status": status,
                    "succeeded": succeeded,
                    "failed": failed,
                }
            )
        return results

    def _phase_view(self) -> tuple[str | None, int, int, str]:
        count = len(self.benchmark_names)
        benchmark = self.current_benchmark
        if benchmark is None:
            return None, count, count, "completed"
        status = "terminating" if self.termination_requested else "running"
        return benchmark, self.benchmark_names.index(benchmark) + 1, count, status

    def _write_supervisor_status(self) -> None:
        benchmark, position, count, status = self._phase_view()
        write_status_atomic(
            self.supervisor_status_path,
            {
                "schema_version": 1,
                "run_id": self.run_id,
                "started_at": self.started_at,
                "current_benchmark": benchmark,
                "benchmark_position": position,
                "benchmark_count": count,
                "benchmark_status": status,
                # Retain the former field as a compatibility alias. It has
                # always represented allocated capacity, not live utilization.
                "active_provider_workers": self._allocated_provider_workers(),
                "allocated_provider_workers": self._allocated_provider_workers(),
                # Compatibility alias for clients that consumed this field
                # before it was correctly named as case-worker utilization.
                "busy_provider_workers": self._busy_case_workers(),
                "busy_case_workers": self._busy_case_workers(),
                "active_provider_requests": self._active_provider_requests(),
                "provider_worker_cap": self.config.max_total_provider_workers,
                "benchmark_results": self._benchmark_results(),
                "checkpoint": {
                    "status": self._checkpoint_last_status,
                    "phase": self._checkpoint_phase,
                    "last_success_at": self._checkpoint_last_success_at,
                    "failure_observed": self.periodic_checkpoint_failed,
                },
            },
        )

    def _mark_pending_not_run(self, model: str | None = None) -> None:
        """Mark unlaunched work as skipped, optionally for one failed model."""

        models = (model,) if model is not None else self.model_names
        for model_name in models:
            pending = self.pending_by_model[model_name]
            for task in tuple(pending):
                store = TaskStatusStore(
                    self._status_file(task),
                    run_id=self.run_id,
                    task_id=task.task_id,
                    benchmark=task.benchmark,
                    provider=task.provider,
                    model=task.model,
                )
                store.finish(
                    status="not_run",
                    exit_code=None,
                    error="Not run because an earlier task for this model failed",
                )
                self.finished[task.task_id] = None
                pending.remove(task)

    def _can_launch(self, task: TaskConfig) -> bool:
        if len(self.active) >= self.config.max_parallel_runs:
            return False
        if any(record.task.model == task.model for record in self.active.values()):
            return False
        if self.config.max_total_provider_workers is None:
            return True
        return (
            self._allocated_provider_workers() + task.provider_workers
            <= self.config.max_total_provider_workers
        )

    def _launch_available(self) -> None:
        while not self.termination_requested:
            # This must be rebuilt after every launch/failure. A failed launch
            # can mark other queued tasks not_run, while a successful launch
            # changes which per-model heads are eligible.
            pending = self._pending_tasks()
            if not pending:
                break
            launched = False
            for task in pending:
                if not self._can_launch(task):
                    continue
                status_file = self._status_file(task)
                log_path = self.log_dir / f"{task.task_id}.log"
                log_path.parent.mkdir(parents=True, exist_ok=True)
                log_handle = log_path.open("ab", buffering=0)
                command = [
                    sys.executable,
                    "-m",
                    "deploy.ingestion.run_ingestion",
                    "--config",
                    str(self.resolved_config_path),
                    "--task-id",
                    task.task_id,
                    "--run-id",
                    self.run_id,
                    "--status-file",
                    str(status_file),
                ]
                try:
                    process = subprocess.Popen(
                        command,
                        stdout=log_handle,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                except OSError as error:
                    log_handle.close()
                    store = TaskStatusStore(
                        status_file,
                        run_id=self.run_id,
                        task_id=task.task_id,
                        benchmark=task.benchmark,
                        provider=task.provider,
                        model=task.model,
                    )
                    store.finish(
                        status="failed",
                        exit_code=1,
                        error=f"Could not launch worker: {error}",
                    )
                    self.pending_by_model[task.model].remove(task)
                    self.finished[task.task_id] = 1
                    self.log(f"Could not launch {task.task_id}: {error}")
                    if self.config.continue_after_benchmark_failure:
                        self._mark_pending_not_run(task.model)
                    else:
                        self._mark_pending_not_run()
                    launched = True
                    break
                self.active[task.task_id] = ProcessRecord(
                    task=task,
                    process=process,
                    status_file=status_file,
                    log_handle=log_handle,
                )
                self.pending_by_model[task.model].remove(task)
                self.log(
                    f"Launched {task.task_id} as PID {process.pid} with "
                    f"{task.provider_workers} provider worker(s)."
                )
                launched = True
                break
            if not launched:
                break
        self._write_supervisor_status()

    def _collect_finished(self) -> None:
        for task_id, record in tuple(self.active.items()):
            return_code = record.process.poll()
            if return_code is None:
                continue
            record.log_handle.close()
            protocol_valid = False
            status_corrupt = False
            if record.status_file.exists():
                try:
                    protocol_valid = mark_process_exit(
                        record.status_file,
                        exit_code=return_code,
                        terminated=self.termination_requested,
                    )
                except (OSError, ValueError, json.JSONDecodeError):
                    status_corrupt = True
            if not record.status_file.exists() or status_corrupt:
                store = TaskStatusStore(
                    record.status_file,
                    run_id=self.run_id,
                    task_id=task_id,
                    benchmark=record.task.benchmark,
                    provider=record.task.provider,
                    model=record.task.model,
                )
                store.finish(
                    status="terminated" if self.termination_requested else "failed",
                    exit_code=return_code or 1,
                    error="Worker exited without publishing structured status",
                )
            effective_code = return_code if protocol_valid else (return_code or 1)
            self.finished[task_id] = effective_code
            del self.active[task_id]
            self.log(f"Worker {task_id} exited with code {effective_code}.")
            if effective_code != 0:
                if self.config.continue_after_benchmark_failure:
                    self._mark_pending_not_run(record.task.model)
                else:
                    self._mark_pending_not_run()
        self._write_supervisor_status()

    def _start_checkpoint(self, phase: str) -> bool:
        if self.termination_requested:
            self.log(f"Skipping {phase} checkpoint during termination.")
            return False
        if self._checkpoint_process is not None:
            self.log("Checkpoint already in flight; not starting another.")
            return True
        try:
            process = subprocess.Popen(
                [
                    "bash",
                    str(REPOSITORY_SYNC),
                    "checkpoint",
                    phase,
                    f"matrix/{self.run_id}",
                ],
                start_new_session=True,
            )
        except OSError as error:
            self.log(f"Could not execute {phase} checkpoint: {error}")
            self._checkpoint_last_status = "failed"
            return False
        self._checkpoint_process = process
        self._checkpoint_phase = phase
        self._checkpoint_started_at = time.monotonic()
        self._checkpoint_last_status = "running"
        self.log(f"{phase.capitalize()} Hugging Face checkpoint started.")
        return True

    def _wait_checkpoint(self, *, timeout: float | None = None) -> bool:
        process = self._checkpoint_process
        if process is None:
            return True
        phase = self._checkpoint_phase or "periodic"
        if timeout is None:
            started = self._checkpoint_started_at
            elapsed = time.monotonic() - started if started is not None else 0
            timeout = max(0, CHECKPOINT_TIMEOUT_SECONDS - elapsed)
        try:
            try:
                return_code = process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                self._checkpoint_last_status = "failed"
                if self.termination_requested:
                    self.log("Stopping Hugging Face checkpoint during termination.")
                else:
                    self.log(
                        f"{phase.capitalize()} Hugging Face checkpoint timed out "
                        f"after {CHECKPOINT_TIMEOUT_SECONDS} seconds; terminating it."
                    )
                self._terminate_checkpoint_process(signal.SIGTERM)
                try:
                    process.wait(timeout=CHECKPOINT_TERMINATION_TIMEOUT_SECONDS)
                except subprocess.TimeoutExpired:
                    self.log("Checkpoint ignored SIGTERM; killing its process group.")
                    self._terminate_checkpoint_process(signal.SIGKILL)
                    try:
                        process.wait(timeout=CHECKPOINT_KILL_REAP_TIMEOUT_SECONDS)
                    except subprocess.TimeoutExpired:
                        self.log(
                            "Checkpoint did not exit after SIGKILL; continuing "
                            "without waiting for its reap."
                        )
                return False
        finally:
            if self._checkpoint_process is process:
                self._checkpoint_process = None
                self._checkpoint_phase = None
                self._checkpoint_started_at = None
        if return_code != 0:
            self._checkpoint_last_status = "failed"
            self.log(f"{phase.capitalize()} Hugging Face checkpoint failed.")
            return False
        self.log(f"{phase.capitalize()} Hugging Face checkpoint completed.")
        self._checkpoint_last_status = "succeeded"
        self._checkpoint_last_success_at = datetime.now(timezone.utc).isoformat()
        return True

    def _poll_checkpoint(self) -> None:
        process = self._checkpoint_process
        if process is None:
            return
        started = self._checkpoint_started_at
        expired = started is not None and time.monotonic() - started >= CHECKPOINT_TIMEOUT_SECONDS
        if process.poll() is None and not expired:
            return
        if not self._wait_checkpoint(timeout=0):
            self.periodic_checkpoint_failed = True

    def _checkpoint(self, phase: str) -> bool:
        # At shutdown, drain any periodic upload before taking the final snapshot.
        if self.termination_requested:
            self.log(f"Skipping {phase} checkpoint during termination.")
            return False
        if self._checkpoint_process is not None:
            if not self._wait_checkpoint():
                self.periodic_checkpoint_failed = True
        return self._start_checkpoint(phase) and self._wait_checkpoint()

    def _dashboard(self) -> str:
        status_files = [self._status_file(task) for task in self.config.tasks]
        benchmark, position, count, benchmark_status = self._phase_view()
        dashboard = render_dashboard(
            run_id=self.run_id,
            started_at=self.started_at,
            status_files=status_files,
            dataset_repo=os.environ.get("HF_DATASET_REPO", "unknown"),
            current_benchmark=benchmark,
            benchmark_position=position,
            benchmark_count=count,
            benchmark_status=benchmark_status,
            allocated_provider_workers=self._allocated_provider_workers(),
            busy_case_workers=self._busy_case_workers(),
            active_provider_requests=self._active_provider_requests(),
            provider_worker_cap=self.config.max_total_provider_workers,
            benchmark_results=self._benchmark_results(),
        )
        checkpoint_status = "yes" if self.periodic_checkpoint_failed else "no"
        return (
            f"{dashboard}\n"
            f"Periodic checkpoint failure observed: {checkpoint_status}"
        )

    def _send_email(self, status: str, *, exit_code: int) -> bool:
        if (
            not self.config.email_required
            and not os.environ.get("SMTP_HOST", "").strip()
            and not os.environ.get("EMAIL_TO", "").strip()
        ):
            self.log("SMTP is not configured; skipping optional email.")
            return True
        environment = dict(os.environ)
        environment.update(
            {
                "JOB_NAME": os.environ.get("JOB_NAME", "tree-ingestion-matrix"),
                "BENCHMARK": "matrix",
                "PROVIDER": "multiple",
                "MODEL": "multiple",
                "OUTPUT_ROOT": str(self.data_repo_root),
            }
        )
        try:
            result = subprocess.run(
                [
                    sys.executable,
                    str(SEND_EMAIL),
                    "--status",
                    status,
                    "--exit-code",
                    str(exit_code),
                    "--started-at",
                    self.started_at,
                    "--finished-at",
                    datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "--detail",
                    self._dashboard(),
                ],
                env=environment,
                check=False,
            )
        except OSError as error:
            self.log(f"Could not execute email client: {error}")
            return False
        return result.returncode == 0

    def run(self) -> int:
        self.status_dir.mkdir(parents=True, exist_ok=False)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        write_resolved_config(
            self.resolved_config_path,
            config=self.config,
            run_id=self.run_id,
            data_repo_root=self.data_repo_root,
        )
        signal.signal(signal.SIGTERM, self.request_termination)
        signal.signal(signal.SIGINT, self.request_termination)
        self._write_supervisor_status()
        self.log(
            f"Starting run {self.run_id} with {len(self.config.tasks)} task(s); "
            f"estimated peak provider workers "
            f"{estimated_peak_provider_workers(self.config)}."
        )

        next_checkpoint = time.monotonic() + self.config.checkpoint_interval_seconds
        next_email = time.monotonic() + self.config.progress_email_interval_seconds
        while self._has_pending_tasks() or self.active:
            self._launch_available()
            self._enforce_termination_deadline()
            self._collect_finished()
            self._poll_checkpoint()
            now = time.monotonic()
            if now >= next_checkpoint and self.active:
                if not self._start_checkpoint("periodic"):
                    self.periodic_checkpoint_failed = True
                next_checkpoint = now + self.config.checkpoint_interval_seconds
            if now >= next_email:
                if not self._send_email("PROGRESS", exit_code=0):
                    self.progress_email_failed = True
                    self.log("Progress email failed; ingestion continues.")
                else:
                    self.log("Progress email sent.")
                next_email = now + self.config.progress_email_interval_seconds
            if self.termination_requested and not self.active:
                break
            time.sleep(1)

        if self.termination_requested and self._checkpoint_process is not None:
            self._wait_checkpoint(timeout=0)
        final_checkpoint_ok = (
            False if self.termination_requested else self._checkpoint("final")
        )
        task_failure = self._has_pending_tasks() or any(
            code != 0 for code in self.finished.values()
        )
        exit_code = (
            143
            if self.termination_requested
            else int(task_failure or not final_checkpoint_ok)
        )
        if self.config.email_required and self.progress_email_failed:
            exit_code = 1
        final_status = "SUCCESS" if exit_code == 0 else "ERROR"
        final_email_ok = self._send_email(final_status, exit_code=exit_code)
        if not final_email_ok:
            self.log("Final email failed.")
        if self.config.email_required and not final_email_ok:
            exit_code = 1
        self.log(f"Run {self.run_id} finished with exit code {exit_code}.")
        return exit_code


def validate_provider_environment(config: MatrixConfig) -> None:
    for task in config.tasks:
        missing = [
            slot
            for slot in task.api_key_slots
            if not any(
                os.environ.get(name, "").strip()
                for name in credential_environment_names(
                    task.provider,
                    slot,
                    api_url=os.environ.get("API_URL"),
                )
            )
        ]
        if missing:
            raise RunConfigError(
                f"Task {task.task_id} is missing configured {task.provider} API key slots {missing}"
            )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--validate-only", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        config = load_run_config(args.config)
        if args.validate_only:
            print(render_validation_summary(config))
            return 0
        for task in config.tasks:
            if not Path(task.dataset).is_file():
                raise RunConfigError(f"Dataset does not exist: {task.dataset}")
        validate_provider_environment(config)
        return MatrixSupervisor(config, config_path=args.config).run()
    except (OSError, RunConfigError, json.JSONDecodeError) as error:
        print(f"[CONFIG ERROR] {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
