"""Characterization and behavioral tests for the generic ingestion progress reporter."""

from datetime import date, datetime
from unittest.mock import MagicMock

import pytest

from src.benchmarks.contracts import (
    BenchmarkCase,
    BenchmarkInteraction,
)
from src.ingestion.contracts import (
    IngestionCaseResult,
    InteractionIngestionResult,
)
from src.ingestion.output import NullIngestionOutput
from tests.ingestion_helpers import normalize_benchmark_case


def _make_interaction(
    *,
    interaction_id: str,
    session_id: str,
    user_text: str = "Hello",
    assistant_text: str = "World",
) -> BenchmarkInteraction:
    return BenchmarkInteraction(
        interaction_id=interaction_id,
        source_id=f"src-{interaction_id}",
        session_id=session_id,
        user_text=user_text,
        assistant_text=assistant_text,
        occurred_at=datetime(2026, 1, 1, 12, 0, 0),
        note_date=date(2026, 1, 1),
        note_ordinal=None,
    )


def _canonical_locomo_case() -> BenchmarkCase:
    # 2 sessions, 3 interactions
    return BenchmarkCase(
        benchmark="locomo",
        case_id="conv-100",
        display_name="LoCoMo Case 100",
        interactions=(
            _make_interaction(interaction_id="int-1", session_id="session-1"),
            _make_interaction(interaction_id="int-2", session_id="session-1"),
            _make_interaction(interaction_id="int-3", session_id="session-2"),
        ),
    )


def _canonical_atant_case() -> BenchmarkCase:
    # 1 session (story), 2 interactions
    return BenchmarkCase(
        benchmark="atant",
        case_id="1",
        display_name="ATANT Case 1",
        interactions=(
            _make_interaction(interaction_id="int-1", session_id="session-a"),
            _make_interaction(interaction_id="int-2", session_id="session-a"),
        ),
    )


def _canonical_longmemeval_case() -> BenchmarkCase:
    # 3 sessions, 4 interactions
    return BenchmarkCase(
        benchmark="longmemeval",
        case_id="case-lme-01",
        display_name="LongMemEval Case 01",
        interactions=(
            _make_interaction(interaction_id="int-1", session_id="sess-alpha"),
            _make_interaction(interaction_id="int-2", session_id="sess-beta"),
            _make_interaction(interaction_id="int-3", session_id="sess-beta"),
            _make_interaction(interaction_id="int-4", session_id="sess-gamma"),
        ),
    )


@pytest.fixture(params=[_canonical_locomo_case, _canonical_atant_case, _canonical_longmemeval_case])
def benchmark_case(request) -> BenchmarkCase:
    return normalize_benchmark_case(request.param())


def _get_reporter_class():
    from src.ingestion.progress import StandardIngestionProgressReporter

    return StandardIngestionProgressReporter


def test_counts_unique_sessions_correctly(benchmark_case):
    """Reporter must accurately count unique sessions across all three benchmarks."""
    ReporterCls = _get_reporter_class()
    logged = []
    reporter = ReporterCls(
        case_idx=1,
        total_cases=1,
        case=benchmark_case,
        log_fn=logged.append,
        output=NullIngestionOutput(),
    )

    expected_unique_sessions = len({i.session_id for i in benchmark_case.turns})
    assert reporter.total_sessions == expected_unique_sessions


def test_counts_interactions_correctly(benchmark_case):
    """Reporter must accurately track total interactions."""
    ReporterCls = _get_reporter_class()
    logged = []
    reporter = ReporterCls(
        case_idx=1,
        total_cases=1,
        case=benchmark_case,
        log_fn=logged.append,
        output=NullIngestionOutput(),
    )

    assert reporter.total_interactions == len(benchmark_case.turns)


def test_reports_case_start_and_completion(benchmark_case):
    """Reporter emits start and complete events for case."""
    ReporterCls = _get_reporter_class()
    logged = []
    output_spy = MagicMock()
    reporter = ReporterCls(
        case_idx=1,
        total_cases=1,
        case=benchmark_case,
        log_fn=logged.append,
        output=output_spy,
    )

    reporter.case_started(benchmark_case)
    assert any("start" in line.lower() or "case" in line.lower() for line in logged)

    result = IngestionCaseResult(
        source=benchmark_case.source,
        case_id=benchmark_case.case_id,
        output_dir=MagicMock(),
        processed_count=len(benchmark_case.turns),
        metrics={"tags": 3},
    )
    reporter.case_completed(result)
    assert any("completed" in line.lower() or "finish" in line.lower() for line in logged)


def test_reports_interaction_start_and_completion(benchmark_case):
    """Reporter tracks interaction progress."""
    ReporterCls = _get_reporter_class()
    logged = []
    reporter = ReporterCls(
        case_idx=1,
        total_cases=1,
        case=benchmark_case,
        log_fn=logged.append,
        output=NullIngestionOutput(),
    )

    interaction = benchmark_case.turns[0]
    reporter.turn_started(benchmark_case, interaction, index=1, total=len(benchmark_case.turns))
    assert any(interaction.turn_id in line for line in logged)

    res = InteractionIngestionResult(
        interaction_id=interaction.turn_id,
        skipped_existing=False,
        memory_worthy=True,
        note_path=MagicMock(),
        metrics={},
    )
    reporter.turn_completed(res)


def test_reports_stage_status_neutrally(benchmark_case):
    """Reporter records pipeline stage updates without benchmark assumptions."""
    ReporterCls = _get_reporter_class()
    logged = []
    reporter = ReporterCls(
        case_idx=1,
        total_cases=1,
        case=benchmark_case,
        log_fn=logged.append,
        output=NullIngestionOutput(),
    )

    reporter.stage_status("int-1", "user_concepts", "success")
    assert any("user_concepts" in line for line in logged)


def test_reports_provider_and_validation_attempts(benchmark_case):
    """Reporter emits provider and validation attempts."""
    ReporterCls = _get_reporter_class()
    logged = []
    reporter = ReporterCls(
        case_idx=1,
        total_cases=1,
        case=benchmark_case,
        log_fn=logged.append,
        output=NullIngestionOutput(),
    )

    reporter.stage_attempt("int-1", "mapping", "provider", current=2, maximum=3)
    assert any("provider" in line.lower() for line in logged)

    reporter.stage_attempt("int-1", "mapping", "validation", current=1, maximum=3)
    assert any("validation" in line.lower() for line in logged)


def test_handles_cached_and_skipped_interactions(benchmark_case):
    """Reporter handles skipped/cached interactions without crashing."""
    ReporterCls = _get_reporter_class()
    logged = []
    reporter = ReporterCls(
        case_idx=1,
        total_cases=1,
        case=benchmark_case,
        log_fn=logged.append,
        output=NullIngestionOutput(),
    )

    res = InteractionIngestionResult(
        interaction_id="int-1",
        skipped_existing=True,
        memory_worthy=False,
        note_path=None,
        metrics={},
    )
    reporter.turn_completed(res)
    assert reporter.skipped_count == 1


def test_uses_neutral_terminology(benchmark_case):
    """Reporter does not output benchmark-specific terminology like Story or Batch."""
    ReporterCls = _get_reporter_class()
    logged = []
    reporter = ReporterCls(
        case_idx=1,
        total_cases=1,
        case=benchmark_case,
        log_fn=logged.append,
        output=NullIngestionOutput(),
    )

    reporter.case_started(benchmark_case)
    for idx, interaction in enumerate(benchmark_case.turns, 1):
        reporter.turn_started(
            benchmark_case,
            interaction,
            index=idx,
            total=len(benchmark_case.turns),
        )
        reporter.turn_completed(
            InteractionIngestionResult(
                interaction_id=interaction.turn_id,
                skipped_existing=False,
                memory_worthy=True,
                note_path=MagicMock(),
                metrics={},
            )
        )
    reporter.case_completed(
        IngestionCaseResult(
            source=benchmark_case.source,
            case_id=benchmark_case.case_id,
            output_dir=MagicMock(),
            processed_count=len(benchmark_case.turns),
            metrics={},
        )
    )

    all_logs = " ".join(logged).lower()
    assert "story" not in all_logs
    assert "batch" not in all_logs
