"""Thread-safe terminal rendering for benchmark ingestion."""

from __future__ import annotations

import os
import re
import shutil
import sys
import threading
import time
import traceback
from typing import Callable, TextIO

from src.evaluations.benchmarking.runtime_contracts import CaseRunSummary
from src.evaluations.ingestion.output import IngestionWorkPlan


class TerminalIngestionOutput:
    """The sole stdout/stderr owner for the unified ingestion CLI."""

    def __init__(
        self,
        *,
        stdout: TextIO | None = None,
        stderr: TextIO | None = None,
        refresh_interval_seconds: float = 5.0,
        min_redraw_interval_seconds: float = 0.25,
        terminal_width: int | None = None,
    ):
        self.stdout = stdout or sys.stdout
        self.stderr = stderr or sys.stderr
        self._lock = threading.RLock()
        self._benchmark = ""
        self._total_cases = 0
        self._workers = 1
        self._completed = 0
        self._worker_statuses: list[str | Callable[[], str]] = []
        self._interactive = False
        self._dashboard_drawn = False
        self._run_active = False
        self._refresh_interval_seconds = refresh_interval_seconds
        self._min_redraw_interval_seconds = (
            min_redraw_interval_seconds
        )
        self._configured_terminal_width = terminal_width
        self._refresh_stop = threading.Event()
        self._redraw_requested = threading.Event()
        self._refresh_thread: threading.Thread | None = None
        self._last_draw_at = 0.0
        self._work_plan: IngestionWorkPlan | None = None
        self._case_turns: dict[str, frozenset[tuple[str, str]]] = {}
        self._case_sessions: dict[
            str,
            frozenset[tuple[str, int]],
        ] = {}
        self._session_turns: dict[
            tuple[str, int],
            frozenset[tuple[str, str]],
        ] = {}
        self._turn_session: dict[
            tuple[str, str],
            tuple[str, int],
        ] = {}
        self._settled_turns: set[tuple[str, str]] = set()
        self._settled_sessions: set[tuple[str, int]] = set()
        self._settled_cases: set[str] = set()
        self._successful_cases: set[str] = set()
        self._failed_cases: set[str] = set()

    @staticmethod
    def _is_tty(stream: TextIO) -> bool:
        isatty = getattr(stream, "isatty", None)
        if not callable(isatty):
            return False
        try:
            return bool(isatty())
        except (OSError, ValueError):
            return False

    @property
    def _dashboard_height(self) -> int:
        return len(self._worker_statuses) + 4

    def _configure_work_plan_locked(
        self,
        work_plan: IngestionWorkPlan | None,
    ) -> None:
        self._work_plan = work_plan
        self._case_turns = {}
        self._case_sessions = {}
        self._session_turns = {}
        self._turn_session = {}
        self._settled_turns = set()
        self._settled_sessions = set()
        self._settled_cases = set()
        self._successful_cases = set()
        self._failed_cases = set()
        if work_plan is None:
            return
        for case in work_plan.cases:
            case_turns = set()
            case_sessions = set()
            for session_index, session in enumerate(case.sessions):
                session_key = (case.case_id, session_index)
                session_turns = frozenset(
                    (case.case_id, interaction_id)
                    for interaction_id in session.interaction_ids
                )
                self._session_turns[session_key] = session_turns
                case_sessions.add(session_key)
                case_turns.update(session_turns)
                for turn_key in session_turns:
                    self._turn_session[turn_key] = session_key
            self._case_turns[case.case_id] = frozenset(case_turns)
            self._case_sessions[case.case_id] = frozenset(
                case_sessions
            )

    def _settle_turn_locked(
        self,
        turn_key: tuple[str, str],
    ) -> None:
        if turn_key not in self._turn_session:
            return
        self._settled_turns.add(turn_key)
        session_key = self._turn_session[turn_key]
        if self._session_turns[session_key].issubset(
            self._settled_turns
        ):
            self._settled_sessions.add(session_key)

    def _settle_case_locked(
        self,
        case_id: str,
        *,
        succeeded: bool,
    ) -> None:
        if case_id not in self._case_turns:
            return
        self._settled_turns.update(self._case_turns[case_id])
        self._settled_sessions.update(
            self._case_sessions[case_id]
        )
        self._settled_cases.add(case_id)
        if succeeded:
            self._successful_cases.add(case_id)
            self._failed_cases.discard(case_id)
        else:
            self._failed_cases.add(case_id)
            self._successful_cases.discard(case_id)

    def _progress_counts(self) -> tuple[int, int, int, int, int, int]:
        total_cases = (
            len(self._work_plan.cases)
            if self._work_plan is not None
            else self._total_cases
        )
        total_sessions = (
            self._work_plan.total_sessions
            if self._work_plan is not None
            else 0
        )
        total_turns = (
            self._work_plan.total_turns
            if self._work_plan is not None
            else 0
        )
        return (
            (
                len(self._settled_cases)
                if self._work_plan is not None
                else self._completed
            ),
            total_cases,
            len(self._settled_sessions),
            total_sessions,
            len(self._settled_turns),
            total_turns,
        )

    def _progress_percentage(self) -> float:
        (
            settled_cases,
            total_cases,
            _settled_sessions,
            _total_sessions,
            settled_turns,
            total_turns,
        ) = self._progress_counts()
        if total_turns:
            return 100.0 * settled_turns / total_turns
        if total_cases:
            return 100.0 * settled_cases / total_cases
        return 100.0

    def _progress_line(self, width: int) -> str:
        (
            settled_cases,
            total_cases,
            settled_sessions,
            total_sessions,
            settled_turns,
            total_turns,
        ) = self._progress_counts()
        percentage = self._progress_percentage()
        suffix = (
            f" · Cases {settled_cases}/{total_cases}"
            f" · Sessions {settled_sessions}/{total_sessions}"
            f" · Turns {settled_turns}/{total_turns}"
        )
        fixed_width = len(f"Overall [] {percentage:5.1f}%")
        bar_width = min(
            30,
            width - fixed_width - len(suffix),
        )
        if bar_width < 5:
            suffix = (
                f" C {settled_cases}/{total_cases}"
                f" S {settled_sessions}/{total_sessions}"
                f" T {settled_turns}/{total_turns}"
            )
            bar_width = min(
                30,
                width - fixed_width - len(suffix),
            )
        if bar_width < 5:
            return self._middle_elide(
                f"Overall {percentage:5.1f}%{suffix}",
                width,
            )
        filled = min(
            bar_width,
            int(bar_width * percentage / 100.0),
        )
        bar = "█" * filled + "░" * (bar_width - filled)
        return f"Overall [{bar}] {percentage:5.1f}%{suffix}"

    def _terminal_columns(self) -> int:
        if self._configured_terminal_width is not None:
            return max(20, self._configured_terminal_width)
        try:
            return max(
                20,
                os.get_terminal_size(self.stdout.fileno()).columns,
            )
        except (AttributeError, OSError, ValueError):
            return max(
                20,
                shutil.get_terminal_size(fallback=(120, 24)).columns,
            )

    @staticmethod
    def _compact_status(status: str) -> str:
        compact = status.replace(" · ", " ")
        compact = re.sub(r"\s+", " ", compact).strip()
        return compact

    @staticmethod
    def _remove_optional_stage_words(status: str) -> str:
        return re.sub(
            r"\b(P[1-4]/4)\s+"
            r"(?:User|Assist|Map|Prune)"
            r"(?:\s+(?:LIVE|cache|skip))?",
            r"\1",
            status,
        )

    @staticmethod
    def _middle_elide(text: str, width: int) -> str:
        if len(text) <= width:
            return text
        if width <= 1:
            return "…"[:width]
        suffix_length = min(24, max(1, (width - 1) // 3))
        prefix_length = width - suffix_length - 1
        return (
            text[:prefix_length]
            + "…"
            + text[-suffix_length:]
        )

    def _worker_line(
        self,
        worker_id: int,
        status: str | Callable[[], str],
        width: int,
    ) -> str:
        prefix = f"  Worker {worker_id}: "
        resolved = self._resolve_status(status)
        full = prefix + resolved
        if len(full) <= width:
            return full

        compact = self._compact_status(resolved)
        full = prefix + compact
        if len(full) <= width:
            return full

        compact = self._remove_optional_stage_words(compact)
        compact = self._compact_status(compact)
        full = prefix + compact
        if len(full) <= width:
            return full

        available = max(1, width - len(prefix))
        return prefix + self._middle_elide(compact, available)

    def _dashboard_lines(self) -> list[str]:
        title = self._benchmark.upper() if self._benchmark else "BENCHMARK"
        width = self._terminal_columns()
        border = "=" * width
        settled_cases = (
            len(self._settled_cases)
            if self._work_plan is not None
            else self._completed
        )
        heading = (
            f"{title} Ingestion Workers Status "
            f"({settled_cases}/{self._total_cases} "
            "cases settled):"
        )
        return [
            border,
            self._middle_elide(heading, width),
            self._progress_line(width),
            *[
                self._worker_line(worker_id, status, width)
                for worker_id, status in enumerate(self._worker_statuses)
            ],
            border,
        ]

    def _resolve_status(
        self,
        status: str | Callable[[], str],
    ) -> str:
        if not callable(status):
            return self._normalized_line(status)
        try:
            return self._normalized_line(status())
        except Exception:
            return "status unavailable"

    def _refresh_loop(self) -> None:
        while True:
            state_changed = self._redraw_requested.wait(
                self._refresh_interval_seconds
            )
            self._redraw_requested.clear()
            if self._refresh_stop.is_set():
                return
            if state_changed:
                remaining = (
                    self._min_redraw_interval_seconds
                    - (time.monotonic() - self._last_draw_at)
                )
                if remaining > 0 and self._refresh_stop.wait(remaining):
                    return
            with self._lock:
                if not self._interactive or not self._run_active:
                    return
                self._draw_dashboard_locked()

    def _start_refresh_locked(self) -> None:
        if (
            not self._interactive
            or self._refresh_interval_seconds <= 0
        ):
            return
        self._refresh_stop.clear()
        self._redraw_requested.clear()
        self._refresh_thread = threading.Thread(
            target=self._refresh_loop,
            name="ingestion-dashboard-refresh",
            daemon=True,
        )
        self._refresh_thread.start()

    def _draw_dashboard_locked(self) -> None:
        if not self._interactive or not self._run_active:
            return
        lines = self._dashboard_lines()
        if self._dashboard_drawn:
            self.stdout.write(f"\033[{self._dashboard_height}A")
        for line in lines:
            self.stdout.write(f"\r\033[K{line}\n")
        self.stdout.flush()
        self._dashboard_drawn = True
        self._last_draw_at = time.monotonic()
        self._redraw_requested.clear()

    def _clear_dashboard_locked(self) -> None:
        if not self._dashboard_drawn:
            return
        height = self._dashboard_height
        self.stdout.write(f"\033[{height}A")
        for _ in range(height):
            self.stdout.write("\r\033[K\n")
        self.stdout.write(f"\033[{height}A")
        self.stdout.flush()
        self._dashboard_drawn = False

    @staticmethod
    def _normalized_line(message: str) -> str:
        return str(message).rstrip("\n")

    def _persistent_message_locked(
        self,
        message: str,
        *,
        stream: TextIO,
    ) -> None:
        redraw = self._dashboard_drawn
        if redraw:
            self._clear_dashboard_locked()
        stream.write(self._normalized_line(message) + "\n")
        stream.flush()
        if redraw:
            self._draw_dashboard_locked()

    def run_started(
        self,
        *,
        benchmark: str,
        total_cases: int,
        workers: int,
        work_plan: IngestionWorkPlan | None = None,
    ) -> None:
        with self._lock:
            self._benchmark = benchmark
            self._total_cases = total_cases
            self._workers = workers
            self._completed = 0
            self._configure_work_plan_locked(work_plan)
            self._worker_statuses = ["Idle"] * workers
            self._interactive = workers > 1 and self._is_tty(self.stdout)
            self._run_active = True
            self._persistent_message_locked(
                f"Processing {total_cases} cases with {workers} worker(s)...",
                stream=self.stdout,
            )
            self._draw_dashboard_locked()
            self._start_refresh_locked()

    def worker_status(
        self,
        worker_id: int,
        message: str | Callable[[], str],
    ) -> None:
        with self._lock:
            if worker_id < 0 or worker_id >= len(self._worker_statuses):
                return
            self._worker_statuses[worker_id] = message
            if self._interactive:
                self._redraw_requested.set()

    def detail(self, message: str) -> None:
        with self._lock:
            if self._workers == 1:
                self._persistent_message_locked(message, stream=self.stdout)

    def turn_completed(
        self,
        *,
        case_id: str,
        interaction_id: str,
    ) -> None:
        with self._lock:
            self._settle_turn_locked((case_id, interaction_id))
            if self._interactive:
                self._redraw_requested.set()

    def case_settled(
        self,
        *,
        case_id: str,
        succeeded: bool,
    ) -> None:
        with self._lock:
            self._settle_case_locked(
                case_id,
                succeeded=succeeded,
            )
            if self._interactive:
                self._redraw_requested.set()

    def info(self, message: str) -> None:
        with self._lock:
            self._persistent_message_locked(message, stream=self.stdout)

    def warning(self, message: str) -> None:
        with self._lock:
            self._persistent_message_locked(
                f"[WARNING] {self._normalized_line(message)}",
                stream=self.stderr,
            )

    def error(
        self,
        message: str,
        *,
        exception: BaseException | None = None,
        include_traceback: bool = False,
    ) -> None:
        with self._lock:
            self._persistent_message_locked(message, stream=self.stderr)
            if exception is not None and include_traceback:
                rendered = "".join(
                    traceback.TracebackException.from_exception(
                        exception
                    ).format()
                ).rstrip("\n")
                self._persistent_message_locked(
                    rendered,
                    stream=self.stderr,
                )

    def case_completed(
        self,
        *,
        completed: int,
        total: int,
        case_id: str,
        turns: int,
        tags: int,
    ) -> None:
        with self._lock:
            self._completed += 1
            self._settle_case_locked(case_id, succeeded=True)
            self._persistent_message_locked(
                f"[{completed}/{total}] done  {case_id}  "
                f"({turns} turns, {tags} tags)",
                stream=self.stdout,
            )

    def case_failed(
        self,
        *,
        case_id: str,
        error: BaseException,
        fatal: bool = False,
        include_traceback: bool = False,
    ) -> None:
        label = "FATAL RUN ERROR" if fatal else "CASE FAILED"
        self.error(
            f"[{label}] {case_id}: {error}",
            exception=error,
            include_traceback=include_traceback,
        )

    def case_retry(
        self,
        *,
        case_id: str,
        attempt: int,
        max_attempts: int,
        wait_seconds: float,
        worker_id: int | None = None,
        case_index: int | None = None,
        total: int | None = None,
    ) -> None:
        prefix = (
            f"[{case_index}/{total}] "
            if case_index is not None and total is not None
            else ""
        )
        message = (
            f"{prefix}{case_id} - provider failure; case retry "
            f"{attempt}/{max_attempts}. Waiting {wait_seconds:.1f}s..."
        )
        if worker_id is not None and self._interactive:
            self.worker_status(worker_id, message)
        else:
            self.info(message)

    def retry_round_completed(
        self,
        *,
        round_number: int,
        initial: bool,
        succeeded: int,
        terminal: int,
        deferred: int,
    ) -> None:
        label = (
            "INITIAL ROUND COMPLETE"
            if initial
            else f"DEFERRED ROUND {round_number} COMPLETE"
        )
        suffix = "deferred" if initial else "still deferred"
        self.info(
            f"[{label}] {succeeded} succeeded, {terminal} terminal, "
            f"{deferred} {suffix}."
        )

    def retry_round_scheduled(
        self,
        *,
        round_number: int,
        deferred: int,
        wait_seconds: float,
        no_progress: bool = False,
    ) -> None:
        if no_progress:
            self.info(
                "[RETRY ROUND] No cases completed; all failed cases will "
                "be retried after cooldown."
            )
        self.info(
            f"[DEFERRED ROUND {round_number}] Retrying {deferred} case(s) "
            f"after {wait_seconds:g} seconds."
        )

    def run_completed(self, summary: CaseRunSummary) -> None:
        with self._lock:
            if self._work_plan is not None:
                for case in self._work_plan.cases:
                    if case.case_id not in self._settled_cases:
                        self._settle_case_locked(
                            case.case_id,
                            succeeded=False,
                        )
            self._refresh_stop.set()
            self._redraw_requested.set()
            self._clear_dashboard_locked()
            self._run_active = False
            self._persistent_message_locked(
                self._progress_line(self._terminal_columns()),
                stream=self.stdout,
            )
            self._persistent_message_locked(
                "Ingestion successfully completed. "
                f"Total: {summary.total_cases}, "
                f"Success: {summary.succeeded_cases}, "
                f"Failed: {summary.failed_cases}",
                stream=self.stdout,
            )

    def close(self) -> None:
        refresh_thread = None
        with self._lock:
            self._refresh_stop.set()
            self._redraw_requested.set()
            refresh_thread = self._refresh_thread
            self._refresh_thread = None
            self._clear_dashboard_locked()
            self._run_active = False
        if (
            refresh_thread is not None
            and refresh_thread is not threading.current_thread()
        ):
            refresh_thread.join()
