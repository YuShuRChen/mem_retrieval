"""Unit tests for deterministic structured fact relevance gating."""

from __future__ import annotations

import pytest
from src.methods.tag_graph.ingestion.structured_fact_gating import (
    gate_structured_facts,
    StructuredFactGateDiagnostic,
    StructuredFactGateResult,
)
from src.methods.tag_graph.ingestion.structured_facts import (
    StructuredFact,
    StructuredFactKind,
    StructuredFactSource,
)


def test_gate_no_llm_concepts_suppresses_all_facts():
    text = "Give me 3 examples."
    fact = StructuredFact(
        kind=StructuredFactKind.COUNT,
        source=StructuredFactSource.USER,
        content="3 examples",
        evidence="3 examples",
        start=8,
        end=18,
        normalized={"value": 3, "unit": "examples"},
    )
    result = gate_structured_facts(
        facts=[fact],
        selected_candidates=[],
        source_text=text,
        source=StructuredFactSource.USER,
    )
    assert result.eligible_facts == ()
    assert len(result.diagnostics) == 1
    assert result.diagnostics[0].action == "suppressed"
    assert result.diagnostics[0].reason == "no_selected_evidence"
    assert result.diagnostics[0].matched_candidate_id is None


def test_gate_fact_inside_selected_evidence():
    text = "My gym membership costs $95 per month."
    fact = StructuredFact(
        kind=StructuredFactKind.MONEY,
        source=StructuredFactSource.USER,
        content="$95 per month",
        evidence="$95 per month",
        start=24,
        end=37,
        normalized={"amount": "95", "currency": "USD", "period": "month"},
    )
    candidate = {
        "id": "u1",
        "type": "fact",
        "category": "what",
        "content": "gym membership cost",
        "evidence": "gym membership costs $95 per month",
    }
    result = gate_structured_facts(
        facts=[fact],
        selected_candidates=[candidate],
        source_text=text,
        source=StructuredFactSource.USER,
    )
    assert len(result.eligible_facts) == 1
    assert result.eligible_facts[0] == fact
    assert len(result.diagnostics) == 1
    assert result.diagnostics[0].action == "eligible"
    assert result.diagnostics[0].reason == "inside_selected_evidence"
    assert result.diagnostics[0].matched_candidate_id == "u1"


def test_gate_fact_outside_selected_evidence():
    text = "Suppose a hypothetical membership cost $500 per month. Anyway, I prefer morning workouts."
    fact = StructuredFact(
        kind=StructuredFactKind.MONEY,
        source=StructuredFactSource.USER,
        content="$500 per month",
        evidence="$500 per month",
        start=40,
        end=54,
        normalized={"amount": "500", "currency": "USD", "period": "month"},
    )
    candidate = {
        "id": "u1",
        "type": "preference",
        "category": "what",
        "content": "prefers morning workouts",
        "evidence": "I prefer morning workouts",
    }
    result = gate_structured_facts(
        facts=[fact],
        selected_candidates=[candidate],
        source_text=text,
        source=StructuredFactSource.USER,
    )
    assert result.eligible_facts == ()
    assert len(result.diagnostics) == 1
    assert result.diagnostics[0].action == "suppressed"
    assert result.diagnostics[0].reason == "outside_selected_evidence"
    assert result.diagnostics[0].matched_candidate_id is None


def test_gate_fact_inside_evidence_omitted_from_llm_content():
    text = "The appointment takes about 45 minutes."
    fact = StructuredFact(
        kind=StructuredFactKind.DURATION,
        source=StructuredFactSource.USER,
        content="45 minutes",
        evidence="45 minutes",
        start=28,
        end=38,
        normalized={"value": 45, "unit": "minute"},
    )
    candidate = {
        "id": "u1",
        "type": "fact",
        "category": "when",
        "content": "appointment duration",
        "evidence": "appointment takes about 45 minutes",
    }
    result = gate_structured_facts(
        facts=[fact],
        selected_candidates=[candidate],
        source_text=text,
        source=StructuredFactSource.USER,
    )
    assert len(result.eligible_facts) == 1
    assert result.eligible_facts[0] == fact
    assert result.diagnostics[0].action == "eligible"


def test_gate_fact_inside_evidence_and_content():
    text = "My gym membership costs $95 per month."
    fact = StructuredFact(
        kind=StructuredFactKind.MONEY,
        source=StructuredFactSource.USER,
        content="$95 per month",
        evidence="$95 per month",
        start=24,
        end=37,
        normalized={"amount": "95", "currency": "USD", "period": "month"},
    )
    candidate = {
        "id": "u1",
        "type": "fact",
        "category": "what",
        "content": "gym membership costs $95 per month",
        "evidence": "gym membership costs $95 per month",
    }
    result = gate_structured_facts(
        facts=[fact],
        selected_candidates=[candidate],
        source_text=text,
        source=StructuredFactSource.USER,
    )
    assert len(result.eligible_facts) == 1
    assert result.diagnostics[0].action == "eligible"


def test_gate_two_facts_only_one_inside_selected_evidence():
    text = "The membership is $95/month and the contract lasts 12 months."
    fact1 = StructuredFact(
        kind=StructuredFactKind.MONEY,
        source=StructuredFactSource.USER,
        content="$95/month",
        evidence="$95/month",
        start=18,
        end=27,
        normalized={"amount": "95", "currency": "USD", "period": "month"},
    )
    fact2 = StructuredFact(
        kind=StructuredFactKind.DURATION,
        source=StructuredFactSource.USER,
        content="12 months",
        evidence="12 months",
        start=51,
        end=60,
        normalized={"value": 12, "unit": "month"},
    )
    candidate = {
        "id": "u1",
        "type": "fact",
        "category": "what",
        "content": "membership cost",
        "evidence": "membership is $95/month",
    }
    result = gate_structured_facts(
        facts=[fact1, fact2],
        selected_candidates=[candidate],
        source_text=text,
        source=StructuredFactSource.USER,
    )
    assert len(result.eligible_facts) == 1
    assert result.eligible_facts[0] == fact1
    assert result.diagnostics[0].action == "eligible"
    assert result.diagnostics[1].action == "suppressed"


def test_gate_assistant_speaker():
    text = "If a membership were $95 per month, that would cost $1,140 per year. I recommend comparing nearby gyms."
    fact1 = StructuredFact(
        kind=StructuredFactKind.MONEY,
        source=StructuredFactSource.ASSISTANT,
        content="$95 per month",
        evidence="$95 per month",
        start=21,
        end=34,
        normalized={"amount": "95", "currency": "USD", "period": "month"},
    )
    fact2 = StructuredFact(
        kind=StructuredFactKind.MONEY,
        source=StructuredFactSource.ASSISTANT,
        content="$1,140 per year",
        evidence="$1,140 per year",
        start=52,
        end=67,
        normalized={"amount": "1140", "currency": "USD", "period": "year"},
    )
    candidate = {
        "id": "a1",
        "type": "recommendation",
        "category": "what",
        "content": "compare nearby gyms",
        "evidence": "recommend comparing nearby gyms",
    }
    result = gate_structured_facts(
        facts=[fact1, fact2],
        selected_candidates=[candidate],
        source_text=text,
        source=StructuredFactSource.ASSISTANT,
    )
    assert result.eligible_facts == ()
    assert all(d.action == "suppressed" for d in result.diagnostics)


def test_gate_user_assistant_isolation():
    user_text = "My gym costs $95 per month."
    asst_text = "I recommend checking alternatives."

    user_fact = StructuredFact(
        kind=StructuredFactKind.MONEY,
        source=StructuredFactSource.USER,
        content="$95 per month",
        evidence="$95 per month",
        start=13,
        end=26,
        normalized={"amount": "95", "currency": "USD", "period": "month"},
    )

    asst_candidate = {
        "id": "a1",
        "type": "recommendation",
        "category": "what",
        "content": "check alternatives",
        "evidence": "recommend checking alternatives",
    }

    # Gating user fact against assistant candidates + assistant text must suppress it
    result = gate_structured_facts(
        facts=[user_fact],
        selected_candidates=[asst_candidate],
        source_text=user_text,
        source=StructuredFactSource.USER,
    )
    assert result.eligible_facts == ()


def test_gate_multiple_pass1_candidates():
    text = "I study at Stanford and pay $50,000 per year."
    fact = StructuredFact(
        kind=StructuredFactKind.MONEY,
        source=StructuredFactSource.USER,
        content="$50,000 per year",
        evidence="$50,000 per year",
        start=28,
        end=44,
        normalized={"amount": "50000", "currency": "USD", "period": "year"},
    )
    cand1 = {
        "id": "u1",
        "type": "entity",
        "category": "where",
        "content": "Stanford",
        "evidence": "study at Stanford",
    }
    cand2 = {
        "id": "u2",
        "type": "fact",
        "category": "what",
        "content": "tuition cost",
        "evidence": "pay $50,000 per year",
    }
    result = gate_structured_facts(
        facts=[fact],
        selected_candidates=[cand1, cand2],
        source_text=text,
        source=StructuredFactSource.USER,
    )
    assert len(result.eligible_facts) == 1
    assert result.diagnostics[0].matched_candidate_id == "u2"


def test_gate_ellipsized_evidence_strict_span_containment():
    text = "I exercise regularly 3 times per week at the park."
    fact_in_gap = StructuredFact(
        kind=StructuredFactKind.FREQUENCY,
        source=StructuredFactSource.USER,
        content="regularly",
        evidence="regularly",
        start=11,
        end=20,
        normalized={"value": 1, "unit": "regularly"},
    )
    fact_in_span2 = StructuredFact(
        kind=StructuredFactKind.FREQUENCY,
        source=StructuredFactSource.USER,
        content="3 times per week",
        evidence="3 times per week",
        start=21,
        end=37,
        normalized={"count": 3, "period": "week"},
    )
    candidate = {
        "id": "u1",
        "type": "fact",
        "category": "what",
        "content": "workout frequency",
        "evidence": "3 times per week",
    }
    result = gate_structured_facts(
        facts=[fact_in_gap, fact_in_span2],
        selected_candidates=[candidate],
        source_text=text,
        source=StructuredFactSource.USER,
    )

    # fact_in_gap ("regularly") is NOT inside "3 times per week" (21-37)
    # fact_in_span2 ("3 times per week") IS inside evidence (21-37)
    assert len(result.eligible_facts) == 1
    assert result.eligible_facts[0] == fact_in_span2
    assert result.diagnostics[0].action == "suppressed"
    assert result.diagnostics[1].action == "eligible"

