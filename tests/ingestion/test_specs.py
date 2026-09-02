from datetime import date, datetime

import pytest

from src.benchmarks.contracts import BenchmarkCase, BenchmarkInteraction
from src.benchmarks.ingestion_profiles import (
    LOCOMO_PROFILE,
    LONGMEMEVAL_PROFILE,
)


def _case(*, precise: bool) -> BenchmarkCase:
    timestamp = datetime(2026, 1, 2, 15, 30)
    return BenchmarkCase(
        benchmark="longmemeval",
        case_id="case-1",
        display_name="case-1",
        interactions=(
            BenchmarkInteraction(
                interaction_id="turn-1",
                source_id="source-1",
                session_id="session-1",
                user_text="hello",
                assistant_text="world",
                occurred_at=timestamp,
                note_date=date(2026, 1, 2),
                metadata={"timestamp_is_precise": precise},
            ),
        ),
    )


def test_profile_converts_benchmark_case_to_neutral_input():
    converted = LONGMEMEVAL_PROFILE.to_ingestion_inputs(
        (_case(precise=False),),
        rendering_mode="default",
        artifact_name_for=lambda _case: "artifact-1",
    )[0]

    assert converted.source == "longmemeval"
    assert converted.artifact_name == "artifact-1"
    assert converted.turns[0].occurred_on == date(2026, 1, 2)
    assert converted.turns[0].occurred_at is None
    assert [message.role for message in converted.turns[0].messages] == [
        "user",
        "assistant",
    ]


def test_profile_preserves_only_genuinely_precise_timestamp():
    converted = LONGMEMEVAL_PROFILE.to_ingestion_inputs(
        (_case(precise=True),),
        rendering_mode="default",
        artifact_name_for=lambda _case: "artifact-1",
    )[0]

    assert converted.turns[0].occurred_at == datetime(2026, 1, 2, 15, 30)


def test_locomo_default_mode_is_resolved_once():
    assert LOCOMO_PROFILE.resolve_rendering_mode(None) == "speaker_caption"
    assert LOCOMO_PROFILE.resolve_rendering_mode("default") == "speaker_caption"
    with pytest.raises(ValueError, match="Unsupported rendering mode"):
        LOCOMO_PROFILE.resolve_rendering_mode("unknown")
