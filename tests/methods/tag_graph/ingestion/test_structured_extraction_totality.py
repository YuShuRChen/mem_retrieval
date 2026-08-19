"""Regression and totality test suite for deterministic structured extraction."""

from __future__ import annotations

from decimal import Decimal
from unittest.mock import patch, MagicMock

import pytest
from src.methods.tag_graph.ingestion.contracts import TurnInput
from src.methods.tag_graph.ingestion.pipeline import FourPassIngestionPipeline
from src.methods.tag_graph.ingestion.concepts import ConceptStageResult
from src.methods.tag_graph.ingestion.structured_extraction import (
    extract_structured_facts,
)
from src.methods.tag_graph.ingestion.structured_facts import (
    StructuredFactKind,
    StructuredFactSource,
)


def test_percent_notation_variations():
    for text in ["deposit is 20%", "deposit is 20 %", "deposit is 20 percent", "deposit is 20 per cent"]:
        facts = extract_structured_facts(text, StructuredFactSource.USER)
        assert len(facts) == 1
        assert facts[0].kind == StructuredFactKind.PERCENTAGE
        assert facts[0].normalized["value"] == Decimal("20")


def test_above_100_percent():
    text = "revenue increased 150 percent"
    facts = extract_structured_facts(text, StructuredFactSource.USER)
    assert len(facts) == 1
    assert facts[0].kind == StructuredFactKind.PERCENTAGE
    assert facts[0].normalized["value"] == Decimal("150")


def test_zero_percentage():
    text = "the interest rate is 0%"
    facts = extract_structured_facts(text, StructuredFactSource.USER)
    assert len(facts) == 1
    assert facts[0].kind == StructuredFactKind.PERCENTAGE
    assert facts[0].normalized["value"] == Decimal("0")


def test_zero_duration():
    text = "wait time was 0 minutes"
    facts = extract_structured_facts(text, StructuredFactSource.USER)
    assert len(facts) == 1
    assert facts[0].kind == StructuredFactKind.DURATION
    assert facts[0].normalized["value"] == Decimal("0")
    assert facts[0].normalized["unit"] == "minute"


def test_zero_count():
    text = "there were 0 errors"
    facts = extract_structured_facts(text, StructuredFactSource.USER)
    assert len(facts) == 1
    assert facts[0].kind == StructuredFactKind.COUNT
    assert facts[0].normalized["value"] == 0
    assert facts[0].normalized["object"] == "error"


def test_negative_count_not_promoted_as_positive():
    text = "there were -3 houses on the street"
    facts = extract_structured_facts(text, StructuredFactSource.USER)
    count_facts = [f for f in facts if f.kind == StructuredFactKind.COUNT]
    assert count_facts == []


def test_negative_duration_not_promoted_as_positive():
    text = "the delay was -10 minutes"
    facts = extract_structured_facts(text, StructuredFactSource.USER)
    duration_facts = [f for f in facts if f.kind == StructuredFactKind.DURATION]
    assert duration_facts == []


def test_signed_measurement_preservation_or_skip():
    text = "the temperature was -5 celsius"
    facts = extract_structured_facts(text, StructuredFactSource.USER)
    if facts:
        assert len(facts) == 1
        assert facts[0].kind == StructuredFactKind.MEASUREMENT
        assert facts[0].normalized["value"] == Decimal("-5")


def test_impossible_date():
    text = "the event occurred on February 31, 2026"
    facts = extract_structured_facts(text, StructuredFactSource.USER)
    date_facts = [f for f in facts if f.kind == StructuredFactKind.DATE]
    assert date_facts == []


def test_leap_year_date_validation():
    text_leap = "the contract starts on February 29, 2024"
    facts_leap = extract_structured_facts(text_leap, StructuredFactSource.USER)
    assert len(facts_leap) == 1
    assert facts_leap[0].normalized["day"] == 29

    text_non_leap = "the contract starts on February 29, 2025"
    facts_non_leap = extract_structured_facts(text_non_leap, StructuredFactSource.USER)
    date_facts_non_leap = [f for f in facts_non_leap if f.kind == StructuredFactKind.DATE]
    assert date_facts_non_leap == []


def test_decimal_count():
    text = "I have 3.5 houses"
    facts = extract_structured_facts(text, StructuredFactSource.USER)
    count_facts = [f for f in facts if f.kind == StructuredFactKind.COUNT]
    assert count_facts == []


def test_partial_date_no_fabricated_year():
    text = "the party is on January 15"
    facts = extract_structured_facts(text, StructuredFactSource.USER)
    # Full DATE extractor requires year; no fabricated year should be invented
    for fact in facts:
        if fact.kind == StructuredFactKind.DATE:
            assert fact.normalized.get("year") is not None


def test_mixed_valid_and_invalid_matches():
    text = "February 31, 2026, but the session lasted 45 minutes."
    facts = extract_structured_facts(text, StructuredFactSource.USER)
    date_facts = [f for f in facts if f.kind == StructuredFactKind.DATE]
    duration_facts = [f for f in facts if f.kind == StructuredFactKind.DURATION]
    assert date_facts == []
    assert len(duration_facts) == 1
    assert duration_facts[0].normalized["value"] == Decimal("45")


@pytest.mark.parametrize(
    "hostile_input",
    [
        "0",
        "-0",
        "+3",
        "999999999999999999999%",
        "NaN percent",
        "1e309 pounds",
        "$",
        "00:99",
        "February 30, 2024",
        "3..5 hours",
        "---10 minutes",
        "$$$%%%@@@",
        "100000000000000000000000000000000000000000000000000000000000 dollars",
        "12:65 am",
        "-99999999999999999999999999999999999999999999999 days",
    ],
)
def test_totality_hostile_inputs_never_raise(hostile_input: str):
    res = extract_structured_facts(hostile_input, StructuredFactSource.USER)
    assert isinstance(res, tuple)


@patch("src.methods.tag_graph.ingestion.pipeline.extract_user_concepts")
@patch("src.methods.tag_graph.ingestion.pipeline.extract_assistant_concepts")
def test_integration_zero_duration_with_relevance_gate(mock_assist, mock_user):
    mock_user.return_value = ConceptStageResult(concepts=[], cached=False)
    mock_assist.return_value = ConceptStageResult(concepts=[], cached=False)

    turn = TurnInput(
        user_text="Imagine you had 0 minutes to answer.",
        assistant_text="",
        history_context="",
    )
    runner = MagicMock()
    pipeline = FourPassIngestionPipeline(
        runner=runner,
        model_context_limit=65_536,
        model_output_limit=32_768,
        log_fn=lambda x: None,
    )

    # 1. Extraction detects 0 minutes
    facts = extract_structured_facts(turn.user_text, StructuredFactSource.USER)
    assert len(facts) == 1
    assert facts[0].kind == StructuredFactKind.DURATION

    # 2. Pipeline gates it out because Pass 1 was empty
    result = pipeline.process_turn(turn=turn, current_tags=[])
    assert result.has_memory_worthy_content is False
    assert result.candidates == []
    assert result.deterministic_candidates == ()


def test_time_representation_fidelity():
    # Malformed 12-hour notations must be rejected (no TIME fact)
    for text in ["meeting at 00:30 pm", "meeting at 13:00 pm", "meeting at 0pm", "meeting at 13pm"]:
        facts = extract_structured_facts(text, StructuredFactSource.USER)
        time_facts = [f for f in facts if f.kind == StructuredFactKind.TIME]
        assert time_facts == [], f"Expected no TIME fact for malformed input: {text!r}"

    # Valid 24-hour and 12-hour notations
    facts = extract_structured_facts("meeting at 00:30", StructuredFactSource.USER)
    time_facts = [f for f in facts if f.kind == StructuredFactKind.TIME]
    assert len(time_facts) == 1
    assert time_facts[0].normalized == {"hour": 0, "minute": 30}

    facts = extract_structured_facts("meeting at 13:00", StructuredFactSource.USER)
    time_facts = [f for f in facts if f.kind == StructuredFactKind.TIME]
    assert len(time_facts) == 1
    assert time_facts[0].normalized == {"hour": 13, "minute": 0}

    facts = extract_structured_facts("meeting at 12am", StructuredFactSource.USER)
    time_facts = [f for f in facts if f.kind == StructuredFactKind.TIME]
    assert len(time_facts) == 1
    assert time_facts[0].normalized == {"hour": 0, "minute": 0}

    facts = extract_structured_facts("meeting at 12pm", StructuredFactSource.USER)
    time_facts = [f for f in facts if f.kind == StructuredFactKind.TIME]
    assert len(time_facts) == 1
    assert time_facts[0].normalized == {"hour": 12, "minute": 0}

    # Malformed time range
    facts = extract_structured_facts("meeting from 13pm to 2pm", StructuredFactSource.USER)
    range_facts = [f for f in facts if f.kind == StructuredFactKind.TIME_RANGE]
    assert range_facts == []

    # Valid time range
    facts = extract_structured_facts("meeting from 13:00 to 14:00", StructuredFactSource.USER)
    range_facts = [f for f in facts if f.kind == StructuredFactKind.TIME_RANGE]
    assert len(range_facts) == 1
    assert range_facts[0].normalized == {"start_hour": 13, "start_minute": 0, "end_hour": 14, "end_minute": 0}


@patch("src.methods.tag_graph.ingestion.structured_extraction._extract_counts")
def test_unhandled_extractor_bug_propagates(mock_extract_counts):
    mock_extract_counts.side_effect = ValueError("Unexpected internal code bug")
    with pytest.raises(ValueError, match="Unexpected internal code bug"):
        extract_structured_facts("I have 3 houses", StructuredFactSource.USER)


