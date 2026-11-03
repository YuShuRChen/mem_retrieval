"""Unit tests for single contiguous evidence grounding invariants (Issue #4)."""

import pytest
from src.methods.tag_graph.ingestion.contracts import TurnInput
from src.methods.tag_graph.ingestion.evidence import (
    LONGMEMEVAL_EXPORT_SOURCE_FORMAT,
    match_evidence,
)
from src.methods.tag_graph.ingestion.extraction import assess_candidate
from src.methods.tag_graph.ingestion.extraction_contracts import (
    CandidateAssessment,
    CandidateDisposition,
    EvidenceStatus,
)
from src.methods.tag_graph.ingestion.structured_fact_gating import gate_structured_facts
from src.methods.tag_graph.ingestion.structured_extraction import (
    StructuredFactSource,
    extract_structured_facts,
)


def test_1_basic_contiguous_evidence():
    source = "I started running every morning."
    evidence = "started running every morning"
    match = match_evidence(evidence, current_source=source)
    assert match.status is EvidenceStatus.CURRENT_SOURCE
    assert len(match.spans) == 1
    assert match.spans[0].text == "started running every morning"


def test_2_harmful_ellipsis_stitching_rejected():
    source = "I like apples, but I do not eat them every day."
    evidence = "I like apples ... every day"
    match = match_evidence(evidence, current_source=source)
    assert match.status is EvidenceStatus.NONCONTIGUOUS
    assert not match.grounded


def test_3_multiple_facts_stitched_rejected():
    source = "I moved to Seattle in 2022. I moved to Boston in 2025."
    evidence = "moved to Seattle ... moved to Boston"
    match = match_evidence(evidence, current_source=source)
    assert match.status is EvidenceStatus.NONCONTIGUOUS
    assert not match.grounded


def test_4_literal_source_ellipsis_remains_valid():
    source = "I don't know... maybe Seattle."
    evidence = "I don't know... maybe Seattle."
    match = match_evidence(evidence, current_source=source)
    assert match.status is EvidenceStatus.CURRENT_SOURCE
    assert len(match.spans) == 1
    assert match.spans[0].text == "I don't know... maybe Seattle."


def test_5_unicode_literal_ellipsis():
    source = "I don't know… maybe Seattle."
    evidence = "I don't know… maybe Seattle."
    match = match_evidence(evidence, current_source=source)
    assert match.status is EvidenceStatus.CURRENT_SOURCE
    assert len(match.spans) == 1

    source_no_ellipsis = "I don't know, but maybe Seattle."
    evidence_ellipsis = "I don't know… Seattle"
    match2 = match_evidence(evidence_ellipsis, current_source=source_no_ellipsis)
    assert match2.status is EvidenceStatus.NONCONTIGUOUS


def test_6_case_normalization_remains_safe():
    source = "I Prefer Morning Workouts"
    evidence = "i prefer morning workouts"
    match = match_evidence(evidence, current_source=source)
    assert match.status is EvidenceStatus.CURRENT_SOURCE
    assert len(match.spans) == 1
    assert match.canonical_evidence == "I Prefer Morning Workouts"


def test_7_whitespace_normalization_remains_safe():
    source = "I prefer morning workouts"
    evidence = "I   prefer morning workouts"
    match = match_evidence(evidence, current_source=source)
    assert match.status is EvidenceStatus.CURRENT_SOURCE
    assert len(match.spans) == 1


@pytest.mark.parametrize(
    ("source", "evidence"),
    [
        ("The value is 95 / 100", "The value is 9"),
        ("vitamin B12 / 100", "vitamin B"),
        ("H0 / 10", "H"),
        ("define covered transaction1 / 1", "define covered transaction"),
    ],
)
def test_7a_pagination_suffix_cannot_split_an_alphanumeric_token(source, evidence):
    match = match_evidence(evidence, current_source=source)
    assert match.status is EvidenceStatus.NOT_FOUND


def test_8_cannot_skip_intervening_negation_word():
    source = "I do not prefer morning workouts."
    evidence = "I prefer morning workouts"
    match = match_evidence(evidence, current_source=source)
    assert match.status is EvidenceStatus.NOT_FOUND


def test_9_wrong_speaker_behavior_preserved():
    user = "I moved to Seattle."
    assistant = "That sounds exciting."
    evidence = "I moved to Seattle."

    # Assistant candidate checking user source
    match = match_evidence(evidence, current_source=assistant, wrong_speaker_source=user)
    assert match.status is EvidenceStatus.WRONG_SPEAKER


def test_10_previous_context_behavior_preserved():
    prev = "I moved to Seattle."
    curr = "I still live there."
    evidence = "I moved to Seattle."

    match = match_evidence(evidence, current_source=curr, previous_context=prev)
    assert match.status is EvidenceStatus.PREVIOUS_CONTEXT


def test_11_noncontiguous_candidate_gets_targeted_repair():
    assessment = CandidateAssessment(
        temporary_id="c1",
        raw_index=0,
        raw={
            "type": "preference",
            "category": "what",
            "content": "likes apples",
            "evidence": "I like ... apples",
        },
    )

    res = assess_candidate(
        assessment,
        current_source="I like red apples",
        previous_context="",
        wrong_speaker_source="",
        allowed_types={"preference"},
    )

    assert res.disposition is CandidateDisposition.LLM_REPAIRABLE
    assert res.reason == "noncontiguous_evidence"
    assert res.candidate == {
        "type": "preference",
        "category": "what",
        "content": "likes apples",
    }


def test_12_relevance_gate_receives_one_span():
    text = "Membership costs $95 per month."
    facts = extract_structured_facts(text, StructuredFactSource.USER)
    match = match_evidence("Membership costs $95 per month", current_source=text)
    assert len(match.spans) == 1

    candidate = {
        "id": "u1",
        "type": "fact",
        "category": "what",
        "content": "membership costs $95 per month",
        "evidence": "Membership costs $95 per month",
        "_match": match,
    }

    gated = gate_structured_facts(facts, [candidate], text, StructuredFactSource.USER)
    assert len(gated.eligible_facts) == 1
    assert gated.eligible_facts[0].content == "$95 per month"


def test_12a_aggregate_range_reconstruction_does_not_expand_structured_facts():
    text = "1. Pay $20.\n2. Wait 3 days.\n3. Pay $40."
    facts = extract_structured_facts(text, StructuredFactSource.USER)
    candidate = {
        "id": "u1",
        "type": "fact",
        "category": "what",
        "content": "three payment and waiting instructions",
        "evidence": text,
        "_aggregate_range_reconstruction": True,
    }

    gated = gate_structured_facts(
        facts,
        [candidate],
        text,
        StructuredFactSource.USER,
    )

    assert gated.eligible_facts == ()
    assert all(item.reason == "no_selected_evidence" for item in gated.diagnostics)


@pytest.mark.parametrize(
    ("source", "evidence"),
    [
        ("finish itShare Prompt", "finish it"),
        ("Please go ahead\uc9c0\uae08 \ubc88\uc5ed\ud558\uae30", "Please go ahead"),
        ("define covered transaction / 1", "define covered transaction"),
        ("\u4ee5\u82f1\u8bed\u542c\u529b\u65b9\u6cd5\u4e3a\u4e3b\u9898\u63d0\u51fa\u51e0\u4e2a\u95ee\u9898", "\u63d0\u51fa\u51e0\u4e2a\u95ee\u9898"),
    ],
)
def test_export_and_cjk_boundaries_ground_exact_source_spans(source, evidence):
    match = match_evidence(evidence, current_source=source)
    assert match.status is EvidenceStatus.CURRENT_SOURCE
    assert match.spans[0].text == evidence


def test_ordinary_embedded_latin_substring_remains_rejected():
    match = match_evidence("cat", current_source="concatenate this")
    assert match.status is EvidenceStatus.NOT_FOUND


@pytest.mark.parametrize(
    ("source", "evidence"),
    [
        ("Please go ahead任意文本 unrelated text", "Please go ahead"),
        ("任意文本Please go ahead", "Please go ahead"),
    ],
)
def test_arbitrary_cjk_adjacency_does_not_create_a_latin_boundary(source, evidence):
    match = match_evidence(evidence, current_source=source)
    assert match.status is EvidenceStatus.NOT_FOUND


@pytest.mark.parametrize(
    "source",
    [
        "I use catShare Prompting in code",
        "cat1 / 1 is part of the sentence",
        "Share Promptcat",
    ],
)
def test_export_markers_only_count_as_complete_turn_suffixes(source):
    match = match_evidence("cat", current_source=source)
    assert match.status is EvidenceStatus.NOT_FOUND


@pytest.mark.parametrize(
    ("source", "evidence"),
    [
        ("hi1 / 1", "hi"),
        ("keep the normalization until 5NF1 / 1지금 번역하기", "keep the normalization until 5NF"),
        ("give a creative out of the box solution1 / 1", "give a creative out of the box solution"),
        (
            "Please answer the question지금 번역하기CopyCopy HTMLRead Aloud⏹️ Stop7 chars | 2 words",
            "Please answer the question",
        ),
    ],
)
def test_longmemeval_export_scope_recovers_documented_suffixes(source, evidence):
    unscoped = match_evidence(evidence, current_source=source)
    assert unscoped.status is EvidenceStatus.NOT_FOUND

    scoped = match_evidence(
        evidence,
        current_source=source,
        source_format=LONGMEMEVAL_EXPORT_SOURCE_FORMAT,
    )
    assert scoped.status is EvidenceStatus.CURRENT_SOURCE
    assert scoped.canonical_evidence == evidence


@pytest.mark.parametrize(
    ("source", "evidence"),
    [
        ("vitamin B12 / 100", "vitamin B"),
        ("H0 / 10", "H"),
    ],
)
def test_longmemeval_export_scope_does_not_relax_arbitrary_identifiers(
    source, evidence
):
    match = match_evidence(
        evidence,
        current_source=source,
        source_format=LONGMEMEVAL_EXPORT_SOURCE_FORMAT,
    )
    assert match.status is EvidenceStatus.NOT_FOUND


def test_markdown_escape_normalization_returns_original_source_span():
    source = "* styling\\_tip: Wear the shirt.\nsearch\\_query: black boots"
    evidence = "styling_tip: Wear the shirt. search_query: black boots"

    match = match_evidence(evidence, current_source=source)

    assert match.status is EvidenceStatus.CURRENT_SOURCE
    assert match.canonical_evidence == (
        "styling\\_tip: Wear the shirt.\nsearch\\_query: black boots"
    )
    assert match.spans[0].text == match.canonical_evidence
    assert "whitespace" in match.normalizations
    assert "markdown_escape" in match.normalizations


@pytest.mark.parametrize(
    ("source", "evidence"),
    [
        (
            "she ____ always_____ to bring her books.",
            "she _____ always_____ to bring her books.",
        ),
        ("Choose __ from the list.", "Choose _____ from the list."),
        (
            r"she \_\_\_\_ always\_\_\_\_\_ to bring her books.",
            "she _____ always_____ to bring her books.",
        ),
    ],
)
def test_blank_placeholder_width_normalization_returns_original_span(
    source, evidence
):
    match = match_evidence(evidence, current_source=source)

    assert match.status is EvidenceStatus.CURRENT_SOURCE
    assert match.canonical_evidence == source
    assert "placeholder_width" in match.normalizations


@pytest.mark.parametrize(
    ("source", "evidence"),
    [
        ("account_id is stable", "account__id is stable"),
        ("foo__bar is an identifier", "foo_____bar is an identifier"),
        ("__init__ is a method", "_____init__ is a method"),
        ("The blank is ____ here.", "The blank is _____ elsewhere."),
    ],
)
def test_placeholder_normalization_does_not_weaken_identifiers_or_prose(
    source, evidence
):
    match = match_evidence(evidence, current_source=source)

    assert match.status is EvidenceStatus.NOT_FOUND


def test_literal_ellipses_survive_whitespace_normalization_without_wildcards():
    source = (
        '1. "What do you think about..."\n'
        '2. "Can you tell me more about..."'
    )
    evidence = (
        '1. "What do you think about..." '
        '2. "Can you tell me more about..."'
    )

    match = match_evidence(evidence, current_source=source)
    assert match.status is EvidenceStatus.CURRENT_SOURCE
    assert match.canonical_evidence == source

    omitted = match_evidence(
        '1. "What do you think about..." 2. "another phrase..."',
        current_source=source,
    )
    assert omitted.status is EvidenceStatus.NONCONTIGUOUS
