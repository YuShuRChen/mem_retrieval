"""Local daily token accounting and preflight reservations for API evaluations.

OpenAI's complimentary-token counters reset at 00:00 UTC.  This ledger tracks
only calls made through evaluation runners that use it; unrelated API traffic
must be accounted for separately by lowering the configured limits.
"""

from __future__ import annotations

import fcntl
import json
import os
import tempfile
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping


DEFAULT_DAILY_LIMITS = {"large": 250_000, "small": 2_500_000}
_SMALL_MODEL_MARKERS = ("-mini", "-nano")


def complimentary_pool(model: str) -> str:
    """Return the complimentary-token pool used by a supported text model."""

    lowered = model.lower()
    return "small" if any(marker in lowered for marker in _SMALL_MODEL_MARKERS) else "large"


class DailyTokenBudgetExceeded(RuntimeError):
    """Raised before API work when a planned run could exceed a daily limit."""


class DailyTokenLedger:
    """Concurrency-safe JSON ledger with conservative run reservations."""

    def __init__(
        self,
        path: Path,
        *,
        limits: Mapping[str, int] = DEFAULT_DAILY_LIMITS,
        reservation_ttl: timedelta = timedelta(hours=6),
    ) -> None:
        self.path = path
        self.lock_path = path.with_suffix(path.suffix + ".lock")
        self.limits = {name: int(value) for name, value in limits.items()}
        self.reservation_ttl = reservation_ttl

    @staticmethod
    def utc_day() -> str:
        return datetime.now(timezone.utc).date().isoformat()

    def _empty(self) -> dict[str, Any]:
        return {
            "version": 1,
            "timezone": "UTC",
            "daily_limits": self.limits,
            "days": {},
            "active_reservations": {},
        }

    def _load(self) -> dict[str, Any]:
        if not self.path.is_file():
            return self._empty()
        return json.loads(self.path.read_text(encoding="utf-8"))

    def _write(self, state: Mapping[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(
            prefix=self.path.name + ".", suffix=".tmp", dir=self.path.parent
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(state, handle, indent=2, sort_keys=True)
                handle.write("\n")
            os.replace(temporary, self.path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    @contextmanager
    def _locked_state(self) -> Iterator[dict[str, Any]]:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a+", encoding="utf-8") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            state = self._load()
            state["daily_limits"] = self.limits
            self._prune_expired(state)
            yield state
            self._write(state)
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)

    def _prune_expired(self, state: dict[str, Any]) -> None:
        now = datetime.now(timezone.utc)
        reservations = state.setdefault("active_reservations", {})
        for run_id, reservation in list(reservations.items()):
            expires = datetime.fromisoformat(reservation["expires_at"])
            if expires <= now:
                del reservations[run_id]

    @staticmethod
    def _day_state(state: dict[str, Any], day: str) -> dict[str, Any]:
        days = state.setdefault("days", {})
        return days.setdefault(
            day,
            {
                "large": {"used_tokens": 0, "requests": []},
                "small": {"used_tokens": 0, "requests": []},
            },
        )

    @staticmethod
    def _reserved(state: Mapping[str, Any], day: str, pool: str) -> int:
        return sum(
            int(item.get("estimated_tokens", {}).get(pool, 0))
            for item in state.get("active_reservations", {}).values()
            if item.get("day_utc") == day
        )

    def reserve(
        self,
        estimates: Mapping[str, int],
        *,
        source: str,
    ) -> tuple[str, dict[str, Any]]:
        """Atomically validate and reserve a run's conservative token estimate."""

        day = self.utc_day()
        run_id = str(uuid.uuid4())
        with self._locked_state() as state:
            day_state = self._day_state(state, day)
            report: dict[str, Any] = {
                "day_utc": day,
                "ledger": str(self.path),
                "source": source,
                "estimated_tokens": {},
                "used_before": {},
                "reserved_by_other_runs": {},
                "daily_limits": self.limits,
                "remaining_after_estimate": {},
            }
            failures = []
            for pool, limit in self.limits.items():
                estimate = int(estimates.get(pool, 0))
                used = int(day_state[pool]["used_tokens"])
                reserved = self._reserved(state, day, pool)
                remaining = limit - used - reserved - estimate
                report["estimated_tokens"][pool] = estimate
                report["used_before"][pool] = used
                report["reserved_by_other_runs"][pool] = reserved
                report["remaining_after_estimate"][pool] = remaining
                if remaining < 0:
                    failures.append(
                        f"{pool}: used {used:,} + reserved {reserved:,} + "
                        f"estimated {estimate:,} > limit {limit:,}"
                    )
            if failures:
                raise DailyTokenBudgetExceeded(
                    "Daily complimentary-token preflight failed (UTC): "
                    + "; ".join(failures)
                )
            now = datetime.now(timezone.utc)
            state["active_reservations"][run_id] = {
                "day_utc": day,
                "source": source,
                "estimated_tokens": {
                    pool: int(estimates.get(pool, 0)) for pool in self.limits
                },
                "created_at": now.isoformat(),
                "expires_at": (now + self.reservation_ttl).isoformat(),
            }
        return run_id, report

    def release(self, run_id: str) -> None:
        with self._locked_state() as state:
            state.setdefault("active_reservations", {}).pop(run_id, None)

    def record_usage(
        self,
        *,
        record_id: str,
        model: str,
        namespace: str,
        prompt_tokens: int | None,
        completion_tokens: int | None,
        source: str,
        day_utc: str | None = None,
    ) -> None:
        """Record one completed API response, deduplicated by response identity."""

        if prompt_tokens is None or completion_tokens is None:
            return
        day = day_utc or self.utc_day()
        pool = complimentary_pool(model)
        total = int(prompt_tokens) + int(completion_tokens)
        with self._locked_state() as state:
            day_state = self._day_state(state, day)
            requests = day_state[pool]["requests"]
            if any(item.get("record_id") == record_id for item in requests):
                return
            requests.append(
                {
                    "record_id": record_id,
                    "model": model,
                    "namespace": namespace,
                    "prompt_tokens": int(prompt_tokens),
                    "completion_tokens": int(completion_tokens),
                    "total_tokens": total,
                    "source": source,
                    "recorded_at": datetime.now(timezone.utc).isoformat(),
                }
            )
            day_state[pool]["used_tokens"] = int(
                day_state[pool]["used_tokens"]
            ) + total
