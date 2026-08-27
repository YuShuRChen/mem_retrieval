import io
import threading

from src.evaluations.ingestion import terminal_output as terminal_output_module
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


def test_dashboard_default_elapsed_refresh_is_one_second():
    output = TerminalIngestionOutput(
        stdout=io.StringIO(),
        stderr=io.StringIO(),
    )

    assert output._refresh_interval_seconds == 1.0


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


def test_overall_progress_starts_from_persisted_turns():
    base_plan = make_work_plan()
    work_plan = IngestionWorkPlan(
        cases=base_plan.cases,
        completed_turns=frozenset(
            {
                ("case-1", "turn-1"),
                ("case-1", "turn-2"),
                ("case-1", "turn-3"),
            }
        ),
    )
    output = TerminalIngestionOutput(
        stdout=io.StringIO(),
        stderr=io.StringIO(),
        terminal_width=120,
    )
    output.run_started(
        benchmark="longmemeval",
        total_cases=2,
        workers=2,
        work_plan=work_plan,
    )

    progress = output._progress_line(120)
    assert "75.0%" in progress
    assert "Cases 1/2" in progress
    assert "Sessions 2/3" in progress
    assert "Turns 3/4" in progress

    output.turn_completed(case_id="case-1", interaction_id="turn-1")
    assert "75.0%" in output._progress_line(120)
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
    assert "Ingestion completed successfully" in rendered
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
    assert "case-1" in rendered
    assert "mapping" in rendered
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
        terminal_height=24,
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


def test_worker_and_case_columns_are_aligned():
    output = TerminalIngestionOutput(
        stdout=FakeTTY(),
        stderr=io.StringIO(),
        terminal_width=120,
        terminal_height=30,
        refresh_interval_seconds=60,
    )
    output.run_started(
        benchmark="longmemeval",
        total_cases=500,
        workers=80,
    )
    output.worker_status(
        8,
        "[9/500] 58ef2f1c · S3/50 T3/6 · P3/4 Map · "
        "A1/3 · V1/3 · 01:56",
    )
    output.worker_status(
        34,
        "[35/500] 8550ddae · S1/42 T4/6 · P2/4 Assist · "
        "A1/3 · V1/3 · 02:37",
    )
    output.worker_status(
        35,
        "[36/500] abcdef12 · S1/42 T5/6 · P4/4 Prune · "
        "A1/3 · V1/3 · 02:38",
    )
    output.worker_status(
        36,
        "[37/500] abcdef34 · S1/42 T6/6 · P1/4 User · "
        "A1/3 · V1/3 · 02:39",
    )

    lines = output._dashboard_lines()
    output.close()

    assert any(
        "Worker" in line
        and "Case" in line
        and "Session" in line
        and "Turn" in line
        and "Pass" in line
        and "Validate" in line
        for line in lines
    )
    worker_rows = {
        case_id: next(line for line in lines if case_id in line)
        for case_id in (
            "58ef2f1c",
            "8550ddae",
            "abcdef12",
            "abcdef34",
        )
    }
    assert "       8    9/500  58ef2f1c" in worker_rows["58ef2f1c"]
    assert "      34   35/500  8550ddae" in worker_rows["8550ddae"]
    assert "3/4 Map" in worker_rows["58ef2f1c"]
    assert "2/4 Assist" in worker_rows["8550ddae"]
    assert "4/4 Prune" in worker_rows["abcdef12"]
    assert "1/4 User" in worker_rows["abcdef34"]
    assert len({row.index("1/3") for row in worker_rows.values()}) == 1


def test_locomo_dashboard_uses_aligned_worker_columns():
    output = TerminalIngestionOutput(
        stdout=FakeTTY(),
        stderr=io.StringIO(),
        terminal_width=120,
        terminal_height=24,
        refresh_interval_seconds=60,
    )
    output.run_started(
        benchmark="locomo",
        total_cases=10,
        workers=8,
    )
    output.worker_status(
        0,
        "[1/10] conv-26 · S1/19 T2/24 · P3/4 Map · "
        "A1/3 · V1/3 · 00:12",
    )

    lines = output._dashboard_lines()
    output.close()

    assert any(
        "Worker" in line
        and "Case" in line
        and "Session" in line
        and "Turn" in line
        and "Pass" in line
        and "Validate" in line
        for line in lines
    )
    worker_row = next(line for line in lines if "conv-26" in line)
    assert "1/10" in worker_row
    assert "1/19" in worker_row
    assert "2/24" in worker_row
    assert "3/4 Map" in worker_row
    assert "00:12" in worker_row


def test_case_id_column_fits_selected_case_ids():
    long_case_id = "gpt4_372c3eed_abs"
    work_plan = IngestionWorkPlan(
        cases=(
            IngestionCaseWork(
                case_id=long_case_id,
                sessions=(IngestionSessionWork(("turn-1",)),),
            ),
        )
    )
    output = TerminalIngestionOutput(
        stdout=FakeTTY(),
        stderr=io.StringIO(),
        terminal_width=120,
        terminal_height=24,
        refresh_interval_seconds=60,
    )
    output.run_started(
        benchmark="longmemeval",
        total_cases=1,
        workers=2,
        work_plan=work_plan,
    )
    output.worker_status(
        0,
        f"[1/1] {long_case_id} · S1/1 T1/1 · "
        "P2/4 Assist · A1/3 · V1/3 · 00:12",
    )

    lines = output._dashboard_lines()
    output.close()

    header = next(line for line in lines if "Case ID" in line)
    worker_row = next(line for line in lines if long_case_id in line)
    assert output._case_id_column_width == len(long_case_id)
    assert header.index("Case ID") == worker_row.index(long_case_id)
    assert f"{long_case_id}  " in worker_row
    assert "…" not in worker_row


def test_interactive_case_retry_wait_counts_down(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(
        terminal_output_module.time,
        "monotonic",
        lambda: now[0],
    )
    output = TerminalIngestionOutput(
        stdout=FakeTTY(),
        stderr=io.StringIO(),
        refresh_interval_seconds=60,
    )
    output.run_started(
        benchmark="longmemeval",
        total_cases=500,
        workers=2,
    )
    output.case_retry(
        case_id="case-id",
        attempt=2,
        max_attempts=3,
        wait_seconds=60,
        worker_id=1,
        case_index=9,
        total=500,
    )

    status = output._worker_statuses[1]
    assert callable(status)
    assert output._resolve_status(status).endswith("Waiting 60s...")

    now[0] = 130.0
    assert output._resolve_status(status).endswith("Waiting 30s...")

    now[0] = 160.0
    assert output._resolve_status(status).endswith("Waiting 0s...")
    output.close()


def test_dashboard_aligns_independent_deferred_retry_status():
    output = TerminalIngestionOutput(
        stdout=FakeTTY(),
        stderr=io.StringIO(),
        terminal_width=140,
        refresh_interval_seconds=60,
    )
    output.run_started(
        benchmark="locomo",
        total_cases=10,
        workers=2,
    )
    output.worker_status(
        1,
        "[4/10] conv-42 - deferred retry 2. Waiting 73s...",
    )

    worker_row = next(
        line for line in output._dashboard_lines()
        if "conv-42" in line
    )
    output.close()

    assert "4/10" in worker_row
    assert "Deferred 2" in worker_row
    assert worker_row.rstrip().endswith("73s")


def test_interactive_retry_round_uses_dashboard_countdown(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(
        terminal_output_module.time,
        "monotonic",
        lambda: now[0],
    )
    stdout = FakeTTY()
    output = TerminalIngestionOutput(
        stdout=stdout,
        stderr=io.StringIO(),
        terminal_width=120,
        refresh_interval_seconds=60,
    )
    output.run_started(
        benchmark="longmemeval",
        total_cases=500,
        workers=2,
    )
    output.retry_round_completed(
        round_number=0,
        initial=True,
        succeeded=10,
        terminal=0,
        deferred=4,
    )
    output.retry_round_scheduled(
        round_number=1,
        deferred=4,
        wait_seconds=60,
    )

    heading = output._dashboard_lines()[1]
    assert "Deferred 4" in heading
    assert "Round 1 in 60s" in heading
    assert "[DEFERRED ROUND" not in stdout.getvalue()

    now[0] = 130.0
    assert "Round 1 in 30s" in output._dashboard_lines()[1]
    output.close()


def test_queue_scheduler_shows_deferred_count_without_worker_countdown():
    output = TerminalIngestionOutput(
        stdout=FakeTTY(),
        stderr=io.StringIO(),
        terminal_width=120,
        refresh_interval_seconds=60,
    )
    output.run_started(
        benchmark="longmemeval",
        total_cases=500,
        workers=2,
    )

    output.deferred_queue_updated(3)
    heading = output._dashboard_lines()[1]
    worker_rows = output._dashboard_lines()[4:]

    assert "Deferred 3" in heading
    assert all("Deferred" not in row for row in worker_rows)

    output.deferred_queue_updated(0)
    assert "Deferred" not in output._dashboard_lines()[1]
    output.close()


def test_redirected_case_retry_wait_is_logged_once():
    stdout = io.StringIO()
    output = TerminalIngestionOutput(
        stdout=stdout,
        stderr=io.StringIO(),
    )
    output.run_started(
        benchmark="longmemeval",
        total_cases=500,
        workers=2,
    )
    output.case_retry(
        case_id="case-id",
        attempt=2,
        max_attempts=3,
        wait_seconds=60,
        worker_id=1,
        case_index=9,
        total=500,
    )
    output.close()

    assert stdout.getvalue().count("Waiting 60.0s...") == 1


def test_dashboard_caps_worker_rows_to_terminal_height():
    stdout = FakeTTY()
    output = TerminalIngestionOutput(
        stdout=stdout,
        stderr=io.StringIO(),
        terminal_width=120,
        terminal_height=12,
        refresh_interval_seconds=60,
    )
    output.run_started(
        benchmark="longmemeval",
        total_cases=500,
        workers=20,
    )
    output.worker_status(17, "[18/500] active-case - mapping")
    output.worker_status(19, "[20/500] active-case - pruning")

    lines = output._dashboard_lines()
    output.close()

    assert len(lines) == 11
    assert any("18/500" in line for line in lines)
    assert any("20/500" in line for line in lines)
    assert any("worker(s) hidden" in line for line in lines)
    assert all(len(line) <= 120 for line in lines)


def test_dashboard_redraw_uses_capped_drawn_height():
    stdout = FakeTTY()
    output = TerminalIngestionOutput(
        stdout=stdout,
        stderr=io.StringIO(),
        terminal_width=120,
        terminal_height=12,
        refresh_interval_seconds=60,
    )
    output.run_started(
        benchmark="longmemeval",
        total_cases=500,
        workers=80,
    )
    with output._lock:
        output._draw_dashboard_locked()
    output.close()

    rendered = stdout.getvalue()
    assert "\033[11A" in rendered
    assert "\033[84A" not in rendered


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


def test_run_completed_renders_terminal_failures_distinctly():
    stdout = io.StringIO()
    output = TerminalIngestionOutput(
        stdout=stdout,
        stderr=io.StringIO(),
    )
    output.run_started(
        benchmark="longmemeval",
        total_cases=10,
        workers=1,
    )
    summary = CaseRunSummary(
        total_cases=10,
        succeeded_cases=8,
        failed_cases=2,
        skipped_interactions=0,
        processed_interactions=8,
        failed_case_ids=("case-3", "case-7"),
    )
    output.run_completed(summary)

    rendered = stdout.getvalue()
    assert "Ingestion finished with terminal failures. Total: 10, Success: 8, Failed: 2" in rendered
    assert "Failed cases: case-3, case-7" in rendered
    assert "successfully completed" not in rendered


def test_format_failed_case_ids_capped_preview():
    from src.evaluations.ingestion.terminal_output import format_failed_case_ids

    short_list = ["case-1", "case-2", "case-3"]
    assert format_failed_case_ids(short_list, limit=10) == "case-1, case-2, case-3"

    long_list = [f"case-{i}" for i in range(1, 16)]
    formatted = format_failed_case_ids(long_list, limit=10)
    assert formatted.startswith("case-1, case-2, case-3")
    assert formatted.endswith("... and 5 more")


def test_run_completed_renders_inconsistent_summary_distinctly():
    stdout = io.StringIO()
    output = TerminalIngestionOutput(
        stdout=stdout,
        stderr=io.StringIO(),
    )
    output.run_started(
        benchmark="longmemeval",
        total_cases=10,
        workers=1,
    )
    # Inconsistent summary: 9 succeeded, 0 failed, but total is 10
    summary = CaseRunSummary(
        total_cases=10,
        succeeded_cases=9,
        failed_cases=0,
        skipped_interactions=0,
        processed_interactions=9,
    )
    output.run_completed(summary)

    rendered = stdout.getvalue()
    assert "Ingestion finished with an incomplete or inconsistent summary. Total: 10, Success: 9, Failed: 0" in rendered
    assert "terminal failures" not in rendered
    assert "successfully completed" not in rendered
