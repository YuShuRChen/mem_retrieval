#!/usr/bin/env python3
"""Run one portable benchmark/model task and publish structured progress."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path, PurePosixPath
from typing import Callable, Sequence

from src.commands import ingest_benchmark as ingestion_api
from src.ingestion.results import CaseRunSummary
from src.benchmarks.selection import CaseSelection
from src.commands.ingestion_options import IngestionOptions
from src.ingestion.contracts import CacheMode
from src.ingestion.errors import CaseNeedsInterventionError
from src.ingestion.request_limiter import RequestLimiterSnapshot
from src.ingestion.terminal_output import TerminalIngestionOutput
try:
    from deploy.ingestion.dirty_paths import DirtyPathJournal
except ModuleNotFoundError:  # Direct script execution from this directory.
    from dirty_paths import DirtyPathJournal

try:
    from .progress_state import TaskStatusStore
    from .run_matrix import (
        TaskConfig,
        credential_environment_names,
        load_resolved_task,
    )
except ImportError:  # Direct script execution.
    from progress_state import TaskStatusStore
    from run_matrix import (
        TaskConfig,
        credential_environment_names,
        load_resolved_task,
    )


class StructuredIngestionOutput(TerminalIngestionOutput):
    """Keep human terminal output while publishing machine-readable state."""

    def __init__(self, store: TaskStatusStore) -> None:
        super().__init__()
        self.store = store
        self.summary: CaseRunSummary | None = None

    def run_started(
        self,
        *,
        source,
        total_cases,
        workers,
        work_plan=None,
        method_identity=None,
    ) -> None:
        super().run_started(
            source=source,
            total_cases=total_cases,
            workers=workers,
            work_plan=work_plan,
            method_identity=method_identity or {},
        )
        self.store.run_started(total=total_cases)

    def worker_status(
        self,
        worker_id: int,
        message: str | Callable[[], str],
    ) -> None:
        rendered = message() if callable(message) else message
        super().worker_status(worker_id, rendered)
        active = rendered.strip().lower() != "idle"
        self.store.worker_status(
            worker_id,
            active=active,
            detail=rendered if active else None,
        )

    def deferred_queue_updated(self, deferred: int) -> None:
        super().deferred_queue_updated(deferred)
        self.store.deferred_queue_updated(deferred)

    def request_limiter_status(self, snapshot: RequestLimiterSnapshot) -> None:
        self.store.request_limiter_status(
            sequence=snapshot.sequence,
            current_limit=snapshot.current_limit,
            max_limit=snapshot.max_limit,
            active_requests=snapshot.active_requests,
            active_context_tokens=snapshot.active_context_tokens,
            context_token_budget=snapshot.context_token_budget,
            successful_requests=snapshot.successful_requests,
            overload_events=snapshot.overload_events,
            transport_failure_events=snapshot.transport_failure_events,
            limit_increases=snapshot.limit_increases,
            limit_decreases=snapshot.limit_decreases,
            last_adjustment=snapshot.last_adjustment,
        )

    def case_started(self, *, case_id: str) -> None:
        super().case_started(case_id=case_id)
        self.store.case_started(case_id=case_id)

    def case_completed(
        self,
        *,
        completed: int,
        total: int,
        case_id: str,
        turns: int,
        display_metrics,
    ) -> None:
        super().case_completed(
            completed=completed,
            total=total,
            case_id=case_id,
            turns=turns,
            display_metrics=display_metrics,
        )

    def case_failed(
        self,
        *,
        case_id: str,
        error: BaseException,
        fatal: bool = False,
        include_traceback: bool = False,
    ) -> None:
        super().case_failed(
            case_id=case_id,
            error=error,
            fatal=fatal,
            include_traceback=include_traceback,
        )
        if isinstance(error, CaseNeedsInterventionError):
            self.store.case_needs_intervention(case_id=case_id)

    def case_settled(self, *, case_id: str, succeeded: bool) -> None:
        super().case_settled(case_id=case_id, succeeded=succeeded)
        self.store.case_settled(case_id=case_id, succeeded=succeeded)

    def run_completed(self, summary: CaseRunSummary) -> None:
        if self.summary is not None:
            if self.summary != summary:
                raise RuntimeError(
                    "Published summary differs from returned CaseRunSummary"
                )
            return
        super().run_completed(summary)
        self.summary = summary
        exit_code = 0 if summary.failed_cases == 0 else 2
        self.store.finish(
            status="succeeded" if exit_code == 0 else "failed",
            exit_code=exit_code,
            total=summary.total_cases,
            succeeded=summary.succeeded_cases,
            failed=summary.failed_cases,
            failed_case_ids=summary.failed_case_ids,
        )


def _provider_keys(task: TaskConfig) -> tuple[str, ...]:
    keys = []
    for slot in task.api_key_slots:
        names = credential_environment_names(
            task.provider,
            slot,
            api_url=os.environ.get("API_URL"),
        )
        value = next(
            (
                os.environ.get(name, "").strip()
                for name in names
                if os.environ.get(name, "").strip()
            ),
            "",
        )
        if not value:
            raise ValueError(
                f"Task {task.task_id} requires configured {task.provider} API key slot {slot}"
            )
        keys.append(value)
    return tuple(keys)


def build_options(
    *,
    payload: dict,
    task: TaskConfig,
) -> tuple[IngestionOptions, dict]:
    ingestion = payload["ingestion"]
    data_repo_root = Path(payload["data_repo_root"])
    options = IngestionOptions(
        benchmark=task.ingestion_benchmark,
        dataset_path=Path(task.dataset),
        output_root=data_repo_root / task.output_relative_root,
        split=None,
        selection=CaseSelection(
            limit=None if task.case_ids else task.limit,
            case_ids=task.case_ids,
        ),
        provider=task.provider,
        model=task.model,
        workers=task.workers_per_key,
        request_concurrency_initial_limit=(
            task.request_concurrency_initial_limit
        ),
        request_concurrency_max_limit=task.request_concurrency_max_limit,
        request_context_token_budget=task.request_context_token_budget,
        request_prompt_bytes_per_token=task.request_prompt_bytes_per_token,
        request_concurrency_increase_after_successes=(
            task.request_concurrency_increase_after_successes
        ),
        request_concurrency_decrease_cooldown_seconds=(
            task.request_concurrency_decrease_cooldown_seconds
        ),
        ingestion_mode=ingestion["mode"],
        cache_mode=CacheMode.DEFAULT,
        provider_attempts=ingestion["provider_attempts"],
        validation_attempts=ingestion["validation_attempts"],
        case_attempts=ingestion["case_attempts"],
        rendering_mode=None,
        api_keys=_provider_keys(task),
        model_context_limit=task.context_limit,
        model_output_limit=task.output_limit,
        retry_failed_cases_until_complete=(
            ingestion["retry_failed_cases_until_complete"]
        ),
        fallback_exhausted_extraction_to_empty=(
            ingestion["fallback_exhausted_extraction_to_empty"]
        ),
        deferred_max_attempts=ingestion["deferred_max_attempts"],
    )
    journal_root = Path(
        os.environ.get("DATA_REPO_DIRTY_ROOT", f"{data_repo_root}.dirty")
    )
    journal = DirtyPathJournal(journal_root)

    def mark_case_dirty(case, active: bool) -> None:
        relative = PurePosixPath(task.output_relative_root) / case.artifact_name
        journal.mark(relative.as_posix(), active=active)

    runtime_options = {
        "api_key": options.api_key,
        "url": os.environ.get("API_URL") or None,
        "no_json_mode": False,
        "request_timeout_seconds": ingestion["request_timeout_seconds"],
        "_mark_case_dirty": mark_case_dirty,
    }
    return options, runtime_options


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--status-file", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    payload, task = load_resolved_task(args.config, args.task_id)
    if payload.get("run_id") != args.run_id:
        raise ValueError("Worker run ID does not match the resolved configuration")
    store = TaskStatusStore(
        args.status_file,
        run_id=args.run_id,
        task_id=task.task_id,
        benchmark=task.benchmark,
        provider=task.provider,
        model=task.model,
    )
    output = StructuredIngestionOutput(store)
    try:
        options, runtime_options = build_options(payload=payload, task=task)
        if not options.dataset_path.is_file():
            raise ValueError(f"Dataset path not found: {options.dataset_path}")
        summary = ingestion_api.run_ingestion(
            options,
            runtime_options,
            output=output,
        )
        if output.summary is None:
            output.run_completed(summary)
        elif output.summary != summary:
            raise RuntimeError(
                "Published summary differs from returned CaseRunSummary"
            )
        return 0 if summary.failed_cases == 0 else 2
    except KeyboardInterrupt:
        store.finish(status="terminated", exit_code=130, error="Worker interrupted")
        return 130
    except Exception as error:
        output.error(
            f"[Fatal Error] Ingestion failed: {error}",
            exception=error,
            include_traceback=True,
        )
        snapshot = store.snapshot()
        store.finish(
            status="failed",
            exit_code=1,
            total=int(snapshot["total"]),
            error=f"{type(error).__name__}: {error}",
        )
        return 1
    finally:
        output.close()


if __name__ == "__main__":
    raise SystemExit(main())
