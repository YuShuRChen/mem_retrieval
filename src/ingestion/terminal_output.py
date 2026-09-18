"""Thread-safe terminal rendering for ingestion."""

from __future__ import annotations

import math
import os
import re
import shutil
import sys
import threading
import time
import traceback
from typing import Callable, Mapping, Sequence, TextIO

from src.ingestion.results import CaseRunSummary
from src.ingestion.output import IngestionWorkPlan


def format_failed_case_ids(
    case_ids: Sequence[str],
    *,
    limit: int = 10,
) -> str:
    """Format a capped preview of failed case IDs."""
    visible = list(case_ids[:limit])
    rendered = ", ".join(visible)
    remaining = len(case_ids) - len(visible)
    if remaining > 0:
        rendered += f", ... and {remaining} more"
    return rendered


class TerminalIngestionOutput:
    """The sole stdout/stderr owner for the unified ingestion CLI."""

    def __init__(
        self,
        *,
        stdout: TextIO | None = None,
        stderr: TextIO | None = None,
        refresh_interval_seconds: float = 1.0,
        min_redraw_interval_seconds: float = 0.25,
        terminal_width: int | None = None,
        terminal_height: int | None = None,
    ):
        self.stdout = stdout or sys.stdout
        self.stderr = stderr or sys.stderr
        self._lock = threading.RLock()
        self._benchmark = ""
        self._method_identity: dict[str, object] = {}
        self._total_cases = 0
        self._workers = 1
        self._completed = 0
        self._worker_statuses: list[str | Callable[[], str]] = []
        self._interactive = False
        self._dashboard_drawn = False
        self._drawn_dashboard_height = 0
        self._run_active = False
        self._refresh_interval_seconds = refresh_interval_seconds
        self._min_redraw_interval_seconds = (
            min_redraw_interval_seconds
        )
        self._configured_terminal_width = terminal_width
        self._configured_terminal_height = terminal_height
        self._refresh_stop = threading.Event()
        self._redraw_requested = threading.Event()
        self._refresh_thread: threading.Thread | None = None
        self._last_draw_at = 0.0
        self._work_plan: IngestionWorkPlan | None = None
        self._case_id_column_width = 8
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
        self._deferred_cases = 0
        self._retry_round_number: int | None = None
        self._retry_wait_deadline: float | None = None

    @staticmethod
    def _is_tty(stream: TextIO) -> bool:
        isatty = getattr(stream, "isatty", None)
        if not callable(isatty):
            return False
        try:
            return bool(isatty())
        except (OSError, ValueError):
            return False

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
        self._deferred_cases = 0
        self._retry_round_number = None
        self._retry_wait_deadline = None
        self._case_id_column_width = 8
        if work_plan is None:
            return
        self._case_id_column_width = min(
            24,
            max(
                8,
                *(len(case.case_id) for case in work_plan.cases),
            ),
        )
        for case in work_plan.cases:
            case_turns = set()
            case_sessions = set()
            for session_index, session in enumerate(case.sessions):
                session_key = (case.case_id, session_index)
                session_turns = frozenset(
                    (case.case_id, turn_id)
                    for turn_id in session.turn_ids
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
        for turn_key in work_plan.completed_turns:
            self._settle_turn_locked(turn_key)
        for case in work_plan.cases:
            if self._case_turns[case.case_id].issubset(
                self._settled_turns
            ):
                self._settled_cases.add(case.case_id)
                self._successful_cases.add(case.case_id)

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

    def _terminal_rows(self) -> int:
        if self._configured_terminal_height is not None:
            return max(5, self._configured_terminal_height)
        try:
            return max(
                5,
                os.get_terminal_size(self.stdout.fileno()).lines,
            )
        except (AttributeError, OSError, ValueError):
            return max(
                5,
                shutil.get_terminal_size(fallback=(120, 24)).lines,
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
        resolved = self._resolve_status(status)
        worker_width = len(str(max(0, self._workers - 1)))
        aligned_prefix = f"  Worker {worker_id:>{worker_width}}: "
        compact_prefix = f"  Worker {worker_id}: "
        case_width = len(str(max(0, self._total_cases)))
        case_position = re.match(r"^\[(\d+)/(\d+)\](.*)$", resolved)
        aligned_status = resolved
        if case_position is not None:
            case_index, total, remainder = case_position.groups()
            aligned_status = (
                f"[{case_index:>{case_width}}/{total}]"
                f"{remainder}"
            )
        aligned_status = re.sub(
            r"\b(P[1-4]/4) (User|Assist|Map|Prune)(?= ·)",
            lambda match: (
                f"{match.group(1)} {match.group(2):<6}"
            ),
            aligned_status,
        )

        full = aligned_prefix + aligned_status
        if len(full) <= width:
            return full

        compact = self._compact_status(resolved)
        full = compact_prefix + compact
        if len(full) <= width:
            return full

        compact = self._remove_optional_stage_words(compact)
        compact = self._compact_status(compact)
        full = compact_prefix + compact
        if len(full) <= width:
            return full

        available = max(1, width - len(compact_prefix))
        return compact_prefix + self._middle_elide(compact, available)

    def _worker_table_layout(
        self,
    ) -> tuple[tuple[str, int, str], ...]:
        worker_width = max(
            len("Worker"),
            len(str(max(0, self._workers - 1))),
        )
        case_digits = len(str(max(0, self._total_cases)))
        case_width = max(len("Case"), case_digits * 2 + 1)
        return (
            ("Worker", worker_width, ">"),
            ("Case", case_width, ">"),
            ("Case ID", self._case_id_column_width, "<"),
            ("Session", 7, ">"),
            ("Turn", 4, ">"),
            ("Pass", 12, "<"),
            ("API", 3, ">"),
            ("Validate", 8, ">"),
            ("Elapsed", 8, ">"),
        )

    @staticmethod
    def _empty_worker_columns() -> dict[str, str]:
        return {
            "Worker": "",
            "Case": "—",
            "Case ID": "—",
            "Session": "—",
            "Turn": "—",
            "Pass": "Idle",
            "API": "—",
            "Validate": "—",
            "Elapsed": "—",
        }

    def _parse_worker_columns(self, status: str) -> dict[str, str]:
        columns = self._empty_worker_columns()
        if status == "Idle":
            return columns

        retry = re.match(
            r"^\[(?P<case>\d+/\d+)\]\s+"
            r"(?P<case_id>\S+)\s+-\s+provider failure;\s+"
            r"case retry (?P<attempt>\d+/\d+)\.\s+"
            r"Waiting (?P<remaining>\d+)s\.\.\.$",
            status,
        )
        if retry is not None:
            columns.update(
                {
                    "Case": retry.group("case"),
                    "Case ID": retry.group("case_id"),
                    "Pass": f"Retry {retry.group('attempt')}",
                    "Elapsed": f"{retry.group('remaining')}s",
                }
            )
            return columns

        deferred_retry = re.match(
            r"^\[(?P<case>\d+/\d+)\]\s+"
            r"(?P<case_id>\S+)\s+-\s+deferred retry\s+"
            r"(?P<attempt>\d+)\.\s+"
            r"Waiting (?P<remaining>\d+)s\.\.\.$",
            status,
        )
        if deferred_retry is not None:
            columns.update(
                {
                    "Case": deferred_retry.group("case"),
                    "Case ID": deferred_retry.group("case_id"),
                    "Pass": (
                        "Deferred "
                        f"{deferred_retry.group('attempt')}"
                    ),
                    "Elapsed": f"{deferred_retry.group('remaining')}s",
                }
            )
            return columns

        positioned = re.match(
            r"^\[(?P<case>\d+/\d+)\]\s+"
            r"(?P<case_id>\S+)\s+·\s+"
            r"S(?P<session>\d+/\d+)\s+"
            r"T(?P<turn>\d+/\d+)\s+·\s+"
            r"(?P<detail>.+)$",
            status,
        )
        if positioned is not None:
            columns.update(
                {
                    "Case": positioned.group("case"),
                    "Case ID": positioned.group("case_id"),
                    "Session": positioned.group("session"),
                    "Turn": positioned.group("turn"),
                }
            )
            detail = positioned.group("detail")
            stage = re.match(
                r"^P(?P<pass>\d+/4)\s+"
                r"(?P<name>User|Assist|Map|Prune)"
                r"(?:\s+(?P<state>cache|skip|LIVE))?\s+·\s+"
                r"(?:A(?P<api>\d+/\d+)\s+·\s+"
                r"V(?P<validation>\d+/\d+)\s+·\s+)?"
                r"(?P<elapsed>\d{2}:\d{2}(?::\d{2})?)$",
                detail,
            )
            if stage is not None:
                pass_text = (
                    f"{stage.group('pass')} {stage.group('name')}"
                )
                if stage.group("state"):
                    pass_text += f" {stage.group('state')}"
                columns.update(
                    {
                        "Pass": pass_text,
                        "API": stage.group("api") or "—",
                        "Validate": (
                            stage.group("validation") or "—"
                        ),
                        "Elapsed": stage.group("elapsed"),
                    }
                )
            else:
                columns["Pass"] = detail
            return columns

        generic = re.match(
            r"^\[(?P<case>\d+/\d+)\]\s+"
            r"(?P<case_id>\S+)\s+(?:-|·)\s+(?P<detail>.+)$",
            status,
        )
        if generic is not None:
            columns.update(
                {
                    "Case": generic.group("case"),
                    "Case ID": generic.group("case_id"),
                    "Pass": generic.group("detail"),
                }
            )
            return columns

        columns["Pass"] = status
        return columns

    def _format_table_cell(
        self,
        value: str,
        cell_width: int,
        alignment: str,
    ) -> str:
        fitted = self._middle_elide(value, cell_width)
        if alignment == ">":
            return f"{fitted:>{cell_width}}"
        return f"{fitted:<{cell_width}}"

    def _worker_table_header(self, width: int) -> str | None:
        if self._benchmark.lower() not in {"longmemeval", "locomo"}:
            return None
        header = "  " + "  ".join(
            self._format_table_cell(label, cell_width, alignment)
            for label, cell_width, alignment in self._worker_table_layout()
        )
        return header if len(header) <= width else None

    def _worker_table_line(
        self,
        worker_id: int,
        status: str | Callable[[], str],
    ) -> str:
        columns = self._parse_worker_columns(
            self._resolve_status(status)
        )
        columns["Worker"] = str(worker_id)
        return "  " + "  ".join(
            self._format_table_cell(
                columns[label],
                cell_width,
                alignment,
            )
            for label, cell_width, alignment in self._worker_table_layout()
        )

    def _dashboard_lines(self) -> list[str]:
        title = self._benchmark.upper() if self._benchmark else "BENCHMARK"
        width = self._terminal_columns()
        terminal_rows = self._terminal_rows()
        border = "=" * width
        settled_cases = (
            len(self._settled_cases)
            if self._work_plan is not None
            else self._completed
        )
        heading = (
            f"{title} Ingestion Workers Status "
            f"({settled_cases}/{self._total_cases} "
            "cases settled)"
        )
        run_state = []
        if self._deferred_cases:
            run_state.append(f"Deferred {self._deferred_cases}")
        if self._failed_cases:
            run_state.append(f"Failed {len(self._failed_cases)}")
        if (
            self._retry_round_number is not None
            and self._retry_wait_deadline is not None
        ):
            remaining = max(
                0,
                math.ceil(
                    self._retry_wait_deadline - time.monotonic()
                ),
            )
            run_state.append(
                f"Round {self._retry_round_number} in {remaining}s"
            )
        if run_state:
            heading += " · " + " · ".join(run_state)
        heading += ":"
        table_header = self._worker_table_header(width)
        resolved_statuses = [
            (worker_id, self._resolve_status(status))
            for worker_id, status in enumerate(self._worker_statuses)
        ]

        # Keep one physical terminal row unused. Writing a newline into the
        # bottom-right cell scrolls many terminals, which invalidates the
        # cursor-up count used by the next in-place redraw.
        max_dashboard_lines = max(4, terminal_rows - 1)
        fixed_line_count = 4 + (1 if table_header is not None else 0)
        available_worker_lines = max(
            0,
            max_dashboard_lines - fixed_line_count,
        )
        hidden_workers = 0
        if len(resolved_statuses) <= available_worker_lines:
            visible_statuses = resolved_statuses
        else:
            worker_slots = max(0, available_worker_lines - 1)
            active = [
                item for item in resolved_statuses
                if item[1] != "Idle"
            ]
            idle = [
                item for item in resolved_statuses
                if item[1] == "Idle"
            ]
            visible_statuses = (active + idle)[:worker_slots]
            visible_statuses.sort(key=lambda item: item[0])
            hidden_workers = len(resolved_statuses) - len(
                visible_statuses
            )

        if table_header is None:
            worker_lines = [
                self._worker_line(worker_id, status, width)
                for worker_id, status in visible_statuses
            ]
        else:
            worker_lines = [
                self._worker_table_line(worker_id, status)
                for worker_id, status in visible_statuses
            ]
        if hidden_workers:
            worker_lines.append(
                self._middle_elide(
                    f"  … {hidden_workers} worker(s) hidden to fit "
                    f"{terminal_rows} terminal rows",
                    width,
                )
            )
        return [
            border,
            self._middle_elide(heading, width),
            self._progress_line(width),
            *([table_header] if table_header is not None else []),
            *worker_lines,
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
            if self._drawn_dashboard_height != len(lines):
                self._clear_dashboard_locked()
            else:
                self.stdout.write(
                    f"\033[{self._drawn_dashboard_height}A"
                )
        for line in lines:
            self.stdout.write(f"\r\033[K{line}\n")
        self.stdout.flush()
        self._dashboard_drawn = True
        self._drawn_dashboard_height = len(lines)
        self._last_draw_at = time.monotonic()
        self._redraw_requested.clear()

    def _clear_dashboard_locked(self) -> None:
        if not self._dashboard_drawn:
            return
        height = self._drawn_dashboard_height
        self.stdout.write(f"\033[{height}A")
        for _ in range(height):
            self.stdout.write("\r\033[K\n")
        self.stdout.write(f"\033[{height}A")
        self.stdout.flush()
        self._dashboard_drawn = False
        self._drawn_dashboard_height = 0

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
        source: str,
        total_cases: int,
        workers: int,
        work_plan: IngestionWorkPlan | None = None,
        method_identity: Mapping[str, object] | None = None,
    ) -> None:
        with self._lock:
            self._benchmark = source
            self._method_identity = dict(method_identity or {})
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
            if (
                self._retry_wait_deadline is not None
                and time.monotonic() >= self._retry_wait_deadline
            ):
                self._retry_wait_deadline = None
            self._worker_statuses[worker_id] = message
            if self._interactive:
                self._redraw_requested.set()

    def case_started(self, *, case_id: str) -> None:
        """Accept the machine-readable case lifecycle event."""

        return None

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
        display_metrics: Mapping[str, object],
    ) -> None:
        metric_text = ", ".join(
            f"{name}={value}" for name, value in display_metrics.items()
        )
        detail_parts = [f"{turns} turns"]
        if metric_text:
            detail_parts.append(metric_text)
        with self._lock:
            self._completed += 1
            self._settle_case_locked(case_id, succeeded=True)
            self._persistent_message_locked(
                f"[{completed}/{total}] done  {case_id}  "
                f"({', '.join(detail_parts)})",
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
        message_prefix = (
            f"{prefix}{case_id} - provider failure; case retry "
            f"{attempt}/{max_attempts}."
        )
        if worker_id is not None and self._interactive:
            wait_deadline = time.monotonic() + max(0.0, wait_seconds)

            def countdown_status() -> str:
                remaining = max(
                    0,
                    math.ceil(wait_deadline - time.monotonic()),
                )
                return f"{message_prefix} Waiting {remaining}s..."

            self.worker_status(worker_id, countdown_status)
        else:
            self.info(
                f"{message_prefix} Waiting {wait_seconds:.1f}s..."
            )

    def retry_round_completed(
        self,
        *,
        round_number: int,
        initial: bool,
        succeeded: int,
        terminal: int,
        deferred: int,
    ) -> None:
        with self._lock:
            self._deferred_cases = deferred
            self._retry_wait_deadline = None
            if self._interactive:
                self._redraw_requested.set()
                return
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
        with self._lock:
            self._deferred_cases = deferred
            self._retry_round_number = round_number
            self._retry_wait_deadline = (
                time.monotonic() + max(0.0, wait_seconds)
            )
            if self._interactive:
                self._redraw_requested.set()
                return
        if no_progress:
            self.info(
                "[RETRY ROUND] No cases completed; all failed cases will "
                "be retried after cooldown."
            )
        self.info(
            f"[DEFERRED ROUND {round_number}] Retrying {deferred} case(s) "
            f"after {wait_seconds:g} seconds."
        )

    def deferred_queue_updated(self, deferred: int) -> None:
        """Update the count of cases cooling down outside worker slots."""

        with self._lock:
            self._deferred_cases = max(0, deferred)
            self._retry_round_number = None
            self._retry_wait_deadline = None
            if self._interactive:
                self._redraw_requested.set()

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
            if summary.is_complete:
                self._persistent_message_locked(
                    "Ingestion completed successfully. "
                    f"Total: {summary.total_cases}, "
                    f"Success: {summary.succeeded_cases}, "
                    f"Failed: {summary.failed_cases}",
                    stream=self.stdout,
                )
            elif summary.has_failures:
                self._persistent_message_locked(
                    "Ingestion finished with terminal failures. "
                    f"Total: {summary.total_cases}, "
                    f"Success: {summary.succeeded_cases}, "
                    f"Failed: {summary.failed_cases}",
                    stream=self.stdout,
                )
                if summary.failed_case_ids:
                    self._persistent_message_locked(
                        f"Failed cases: {format_failed_case_ids(summary.failed_case_ids)}",
                        stream=self.stdout,
                    )
            else:
                self._persistent_message_locked(
                    "Ingestion finished with an incomplete or inconsistent summary. "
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
