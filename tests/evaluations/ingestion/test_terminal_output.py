import io
import threading

from src.evaluations.benchmarking.runtime_contracts import CaseRunSummary
from src.evaluations.ingestion.output import (
    IngestionCaseWork,
    IngestionSessionWork,
    IngestionWorkPlan,
)
from src.evaluations.ingestion.terminal_output import (
    TerminalIngestionOutput,
)


class FakeTTY(io.StringIO):
    def isatty(self):
        return True


def make_summary():
    return CaseRunSummary(
        total_cases=2,
        succeeded_cases=2,
        failed_cases=0,
        skipped_interactions=0,
        processed_interactions=3,
    )


def make_work_plan():
    return IngestionWorkPlan(
        cases=(
            IngestionCaseWork(
                case_id="case-1",
                sessions=(
                    IngestionSessionWork(("turn-1", "turn-2")),
                    IngestionSessionWork(("turn-3",)),
                ),
            ),
            IngestionCaseWork(
                case_id="case-2",
                sessions=(
                    IngestionSessionWork(("turn-4",)),
                ),
            ),
        )
    )


def test_overall_progress_is_turn_weighted_and_retry_idempotent():
    output = TerminalIngestionOutput(
        stdout=io.StringIO(),
        stderr=io.StringIO(),
        terminal_width=120,
    )
    output.run_started(
        benchmark="longmemeval",
        total_cases=2,
        workers=2,
        work_plan=make_work_plan(),
    )

    output.turn_completed(case_id="case-1", interaction_id="turn-1")
    output.turn_completed(case_id="case-1", interaction_id="turn-1")

    progress = output._progress_line(120)
    assert "25.0%" in progress
    assert "Cases 0/2" in progress
    assert "Sessions 0/3" in progress
    assert "Turns 1/4" in progress
    output.close()


def test_sessions_and_cases_settle_at_their_exact_boundaries():
    output = TerminalIngestionOutput(
        stdout=io.StringIO(),
        stderr=io.StringIO(),
        terminal_width=120,
    )
    output.run_started(
        benchmark="longmemeval",
        total_cases=2,
        workers=2,
        work_plan=make_work_plan(),
    )

    output.turn_completed(case_id="case-1", interaction_id="turn-1")
    output.turn_completed(case_id="case-1", interaction_id="turn-2")
    assert "Sessions 1/3" in output._progress_line(120)

    output.case_completed(
        completed=1,
        total=2,
        case_id="case-1",
        turns=3,
        tags=2,
    )
    progress = output._progress_line(120)
    assert "75.0%" in progress
    assert "Cases 1/2" in progress
    assert "Sessions 2/3" in progress
    assert "Turns 3/4" in progress

    output.case_settled(case_id="case-2", succeeded=False)
    progress = output._progress_line(120)
    assert "100.0%" in progress
    assert "Cases 2/2" in progress
    assert "Sessions 3/3" in progress
    assert "Turns 4/4" in progress
    output.close()


def test_redirected_multiworker_output_is_stable_and_ansi_free():
    stdout = io.StringIO()
    stderr = io.StringIO()
    output = TerminalIngestionOutput(stdout=stdout, stderr=stderr)

    output.run_started(
        benchmark="longmemeval",
        total_cases=2,
        workers=2,
    )
    output.worker_status(0, "[1/2] case-1 - running")
    output.case_completed(
        completed=1,
        total=2,
        case_id="case-1",
        turns=3,
        tags=4,
    )
    output.warning("unresolved tag")
    output.run_completed(make_summary())

    rendered = stdout.getvalue()
    assert "\033[" not in rendered
    assert "Processing 2 cases with 2 worker(s)..." in rendered
    assert "[1/2] done  case-1  (3 turns, 4 tags)" in rendered
    assert "running" not in rendered
    assert "Ingestion successfully completed" in rendered
    assert stderr.getvalue() == "[WARNING] unresolved tag\n"


def test_tty_dashboard_is_redrawn_around_persistent_messages():
    stdout = FakeTTY()
    stderr = io.StringIO()
    output = TerminalIngestionOutput(stdout=stdout, stderr=stderr)

    output.run_started(
        benchmark="longmemeval",
        total_cases=2,
        workers=2,
    )
    output.worker_status(0, "[1/2] case-1 - mapping")
    output.warning("provider is slow")
    output.case_completed(
        completed=1,
        total=2,
        case_id="case-1",
        turns=1,
        tags=2,
    )
    output.close()

    rendered = stdout.getvalue()
    assert "\033[" in rendered
    assert "LONGMEMEVAL Ingestion Workers Status" in rendered
    assert "[1/2] case-1 - mapping" in rendered
    assert "[1/2] done  case-1" in rendered
    assert stderr.getvalue() == "[WARNING] provider is slow\n"


def test_tty_dashboard_refreshes_callable_status_periodically():
    stdout = FakeTTY()
    refreshed = threading.Event()
    calls = 0

    def status():
        nonlocal calls
        calls += 1
        if calls >= 2:
            refreshed.set()
        return f"elapsed refresh {calls}"

    output = TerminalIngestionOutput(
        stdout=stdout,
        stderr=io.StringIO(),
        refresh_interval_seconds=0.03,
        min_redraw_interval_seconds=0.01,
    )
    output.run_started(
        benchmark="longmemeval",
        total_cases=1,
        workers=2,
    )
    output.worker_status(0, status)

    assert refreshed.wait(0.5)
    output.close()
    assert calls >= 2


def test_worker_state_changes_are_coalesced_before_redraw():
    stdout = FakeTTY()
    rendered = threading.Event()
    calls = 0

    def status():
        nonlocal calls
        calls += 1
        rendered.set()
        return "latest status"

    output = TerminalIngestionOutput(
        stdout=stdout,
        stderr=io.StringIO(),
        refresh_interval_seconds=5,
        min_redraw_interval_seconds=0.05,
    )
    output.run_started(
        benchmark="longmemeval",
        total_cases=1,
        workers=2,
    )
    for _ in range(20):
        output.worker_status(0, status)

    assert calls <= 1
    assert rendered.wait(0.5)
    output.close()
    assert calls == 1


def test_worker_rows_compact_before_middle_elision():
    output = TerminalIngestionOutput(
        stdout=FakeTTY(),
        stderr=io.StringIO(),
        terminal_width=72,
    )
    output.run_started(
        benchmark="longmemeval",
        total_cases=500,
        workers=8,
    )
    output.worker_status(
        7,
        "[8/500] 6f9b354f · S2/50 T7/7 · P4/4 Prune · "
        "A1/3 · V2/3 · 00:03",
    )

    worker_line = output._dashboard_lines()[10]
    output.close()
    assert len(worker_line) <= 72
    assert " · " not in worker_line
    assert "00:03" in worker_line
    assert "…" not in worker_line


def test_non_tty_output_does_not_start_refresh_thread():
    output = TerminalIngestionOutput(
        stdout=io.StringIO(),
        stderr=io.StringIO(),
        refresh_interval_seconds=0.01,
    )
    output.run_started(benchmark="longmemeval", total_cases=1, workers=2)

    assert output._refresh_thread is None


def test_single_worker_details_are_visible():
    stdout = io.StringIO()
    output = TerminalIngestionOutput(
        stdout=stdout,
        stderr=io.StringIO(),
    )

    output.run_started(benchmark="atant", total_cases=1, workers=1)
    output.detail("Pass 1 complete")

    assert "Pass 1 complete\n" in stdout.getvalue()


def test_concurrent_persistent_messages_are_complete_lines():
    stdout = io.StringIO()
    output = TerminalIngestionOutput(
        stdout=stdout,
        stderr=io.StringIO(),
    )
    output.run_started(benchmark="locomo", total_cases=20, workers=2)

    threads = [
        threading.Thread(target=output.info, args=(f"message-{index}",))
        for index in range(20)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    lines = stdout.getvalue().splitlines()
    for index in range(20):
        assert lines.count(f"message-{index}") == 1


def test_tracebacks_are_routed_to_stderr():
    stderr = io.StringIO()
    output = TerminalIngestionOutput(
        stdout=io.StringIO(),
        stderr=stderr,
    )

    try:
        raise RuntimeError("broken")
    except RuntimeError as error:
        output.error(
            "[Fatal Error] failed",
            exception=error,
            include_traceback=True,
        )

    rendered = stderr.getvalue()
    assert "[Fatal Error] failed" in rendered
    assert "Traceback (most recent call last)" in rendered
    assert "RuntimeError: broken" in rendered
