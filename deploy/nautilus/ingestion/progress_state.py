#!/usr/bin/env python3
"""Atomic operational status for Nautilus ingestion matrix tasks."""

from __future__ import annotations

import json
import os
import threading
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping


STATUS_SCHEMA_VERSION = 1
FINAL_STATUSES = frozenset({"succeeded", "failed", "terminated", "not_run"})


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_status_atomic(path: Path, status: Mapping[str, Any]) -> None:
    """Replace one status document without exposing a partial JSON write."""

    if not isinstance(path, Path):
        raise TypeError("status path must be a pathlib.Path")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    payload = json.dumps(status, indent=2, sort_keys=True) + "\n"
    try:
        temporary.write_text(payload, encoding="utf-8")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def read_status(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Status file must contain a JSON object: {path}")
    if data.get("schema_version") != STATUS_SCHEMA_VERSION:
        raise ValueError(f"Unsupported status schema in {path}")
    return data


class TaskStatusStore:
    """Thread-safe state owned by exactly one ingestion worker."""

    def __init__(
        self,
        path: Path,
        *,
        run_id: str,
        task_id: str,
        benchmark: str,
        provider: str,
        model: str,
    ) -> None:
        self.path = path
        self._lock = threading.RLock()
        started_at = utc_now()
        self._state: dict[str, Any] = {
            "schema_version": STATUS_SCHEMA_VERSION,
            "run_id": run_id,
            "task_id": task_id,
            "benchmark": benchmark,
            "provider": provider,
            "model": model,
            "started_at": started_at,
            "updated_at": started_at,
            "status": "starting",
            "total": 0,
            "selected": 0,
            "started": 0,
            "succeeded": 0,
            "failed": 0,
            "in_progress": 0,
            "active_workers": [],
            "deferred": 0,
            "needs_intervention": 0,
            "needs_intervention_case_ids": [],
            "request_limiter": None,
            "finished": 0,
            "failed_case_ids": [],
            "exit_code": None,
            "error": None,
        }
        self._active_workers: set[int] = set()
        self._worker_details: dict[int, str] = {}
        self._started_case_ids: set[str] = set()
        self._succeeded_case_ids: set[str] = set()
        self._failed_case_ids: set[str] = set()
        self._needs_intervention_case_ids: set[str] = set()
        self._request_limiter_sequence: int | None = None
        self._write_locked()

    def _write_locked(self) -> None:
        self._state["updated_at"] = utc_now()
        write_status_atomic(self.path, self._state)

    def _refresh_counts_locked(self) -> None:
        succeeded = len(self._succeeded_case_ids)
        failed = len(self._failed_case_ids)
        finished = succeeded + failed
        active = len(self._active_workers)
        deferred = int(self._state["deferred"])
        self._state.update(
            {
                "succeeded": succeeded,
                "failed": failed,
                "finished": finished,
                "in_progress": active,
                "active_workers": [
                    {
                        "worker_id": worker_id,
                        "detail": self._worker_details.get(worker_id, "active"),
                    }
                    for worker_id in sorted(self._active_workers)
                ],
                "started": len(self._started_case_ids),
                "failed_case_ids": sorted(self._failed_case_ids),
                "needs_intervention": len(
                    self._needs_intervention_case_ids
                ),
                "needs_intervention_case_ids": sorted(
                    self._needs_intervention_case_ids
                ),
            }
        )

    def run_started(self, *, total: int) -> None:
        with self._lock:
            self._state.update(
                {
                    "status": "running",
                    "total": total,
                    "selected": total,
                }
            )
            self._refresh_counts_locked()
            self._write_locked()

    def case_started(self, *, case_id: str) -> None:
        with self._lock:
            self._started_case_ids.add(case_id)
            self._refresh_counts_locked()
            self._write_locked()

    def worker_status(
        self,
        worker_id: int,
        *,
        active: bool,
        detail: str | None = None,
    ) -> None:
        with self._lock:
            if active:
                self._active_workers.add(worker_id)
                rendered = (detail or "").strip()
                self._worker_details[worker_id] = rendered or "active"
            else:
                self._active_workers.discard(worker_id)
                self._worker_details.pop(worker_id, None)
            self._refresh_counts_locked()
            self._write_locked()

    def deferred_queue_updated(self, deferred: int) -> None:
        with self._lock:
            self._state["deferred"] = deferred
            self._refresh_counts_locked()
            self._write_locked()

    def request_limiter_status(
        self,
        *,
        sequence: int,
        current_limit: int,
        max_limit: int,
        active_requests: int,
        active_context_tokens: int,
        context_token_budget: int,
        successful_requests: int = 0,
        overload_events: int = 0,
        transport_failure_events: int = 0,
        limit_increases: int = 0,
        limit_decreases: int = 0,
        last_adjustment: str | None = None,
    ) -> None:
        """Publish the shared limiter state, separate from case workers.

        Snapshots are captured on independent threads and can be written out
        of order, so an older ``active_requests=1`` write could otherwise
        overwrite a newer ``active_requests=0`` one. ``sequence`` is a
        monotonic counter assigned when the snapshot was captured; a write
        whose sequence is not newer than the last one stored is dropped.
        """

        if type(sequence) is not int:
            raise ValueError("sequence must be an integer")
        values = {
            "current_limit": current_limit,
            "max_limit": max_limit,
            "active_requests": active_requests,
            "active_context_tokens": active_context_tokens,
            "context_token_budget": context_token_budget,
            "successful_requests": successful_requests,
            "overload_events": overload_events,
            "transport_failure_events": transport_failure_events,
            "limit_increases": limit_increases,
            "limit_decreases": limit_decreases,
        }
        if any(type(value) is not int or value < 0 for value in values.values()):
            raise ValueError("request limiter status values must be non-negative integers")
        if last_adjustment is not None and not isinstance(last_adjustment, str):
            raise ValueError("last_adjustment must be a string or None")
        values["last_adjustment"] = last_adjustment
        with self._lock:
            if (
                self._request_limiter_sequence is not None
                and sequence <= self._request_limiter_sequence
            ):
                return
            self._request_limiter_sequence = sequence
            self._state["request_limiter"] = values
            self._write_locked()

    def case_settled(self, *, case_id: str, succeeded: bool) -> None:
        with self._lock:
            if succeeded:
                self._succeeded_case_ids.add(case_id)
                self._failed_case_ids.discard(case_id)
                self._needs_intervention_case_ids.discard(case_id)
            else:
                self._failed_case_ids.add(case_id)
                self._succeeded_case_ids.discard(case_id)
            self._refresh_counts_locked()
            self._write_locked()

    def case_needs_intervention(self, *, case_id: str) -> None:
        with self._lock:
            self._needs_intervention_case_ids.add(case_id)
            self._refresh_counts_locked()
            self._write_locked()

    def finish(
        self,
        *,
        status: str,
        exit_code: int | None,
        total: int | None = None,
        succeeded: int | None = None,
        failed: int | None = None,
        failed_case_ids: tuple[str, ...] | list[str] | None = None,
        error: str | None = None,
    ) -> None:
        if status not in FINAL_STATUSES:
            raise ValueError(f"Invalid final task status: {status}")
        with self._lock:
            self._active_workers.clear()
            self._worker_details.clear()
            self._state["deferred"] = 0
            limiter = self._state.get("request_limiter")
            if isinstance(limiter, dict):
                limiter["active_requests"] = 0
                limiter["active_context_tokens"] = 0
            if failed_case_ids is not None:
                self._failed_case_ids = set(failed_case_ids)
            if total is not None:
                self._state["total"] = total
                self._state["selected"] = total
            self._refresh_counts_locked()
            if succeeded is not None:
                self._state["succeeded"] = succeeded
            if failed is not None:
                self._state["failed"] = failed
            self._state["finished"] = (
                int(self._state["succeeded"])
                + int(self._state["failed"])
            )
            self._state.update(
                {
                    "status": status,
                    "exit_code": exit_code,
                    "error": error,
                    "failed_case_ids": sorted(self._failed_case_ids),
                }
            )
            self._write_locked()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return deepcopy(self._state)


def mark_process_exit(
    path: Path,
    *,
    exit_code: int,
    terminated: bool = False,
) -> bool:
    """Reconcile process exit with final status and report protocol validity."""

    status = read_status(path)
    expected = "succeeded" if exit_code == 0 else (
        "terminated" if terminated else "failed"
    )
    if status.get("status") == expected and status.get("exit_code") == exit_code:
        return True
    status["status"] = "terminated" if terminated else "failed"
    status["exit_code"] = exit_code
    status["in_progress"] = 0
    status["active_workers"] = []
    status["deferred"] = 0
    limiter = status.get("request_limiter")
    if isinstance(limiter, dict):
        limiter["active_requests"] = 0
        limiter["active_context_tokens"] = 0
    status["updated_at"] = utc_now()
    status["error"] = (
        "Worker process exit did not match its published final state "
        f"({exit_code})"
    )
    write_status_atomic(path, status)
    return False
