import pytest

from src.methods.tag_graph.ingestion.extraction import (
    assess_response,
    deduplicate_validated,
    normalize_concepts_container,
)
from src.methods.tag_graph.ingestion.extraction_contracts import (
    CandidateDisposition,
    RepairQuality,
)
from src.methods.tag_graph.ingestion.errors import StructuralResponseError


def test_top_level_repairs_and_explicit_empty():
    candidate = {"type": "fact", "content": "x", "evidence": "x"}

    assert normalize_concepts_container({"concepts": candidate}) == [candidate]
    assert normalize_concepts_container({"concepts": "[]"}) == []
    assert normalize_concepts_container({"concepts": []}) == []


@pytest.mark.parametrize(
    "response",
    [
        {},
        {"concepts": None},
        {"concepts": 4},
        {"concepts": "not json"},
        {"concepts": {"metadata": "not a candidate"}},
    ],
)
def test_unusable_top_level_response_is_structural_failure(response):
    with pytest.raises(StructuralResponseError):
        normalize_concepts_container(response)


def test_raw_duplicates_are_excluded_from_unusable_rate():
    garbage = {"type": "fact"}
    response = assess_response(
        [garbage, garbage, None],
        attempt=1,
        current_source="I bought a car",
    )

    assert response.candidates[1].disposition is CandidateDisposition.RAW_DUPLICATE
    assert response.candidates[1].temporary_id == "a1_r2"
    assert response.candidates[1].duplicate_of == "a1_r1"
    assert response.substantive_count == 2
    assert response.unusable_rate == 1.0
    assert response.needs_full_retry is True


def test_missing_content_is_reconstructed_from_grounded_evidence():
    response = assess_response(
        [{"type": "fact", "evidence": "I bought a car"}],
        attempt=1,
        current_source="I bought a car today",
    )
    candidate = response.valid[0]

    assert candidate.disposition is CandidateDisposition.SAFE_REPAIRED
    assert candidate.repair_quality is RepairQuality.SAFE_RECONSTRUCTION
    assert candidate.candidate == {
        "type": "fact",
        "category": "extra",
        "content": "I bought a car",
        "evidence": "I bought a car",
    }


def test_invalid_evidence_is_reconstructed_from_literal_grounded_content():
    response = assess_response(
        [{
            "type": "fact",
            "content": "I bought a new car today",
            "evidence": "The user purchased a vehicle",
        }],
        attempt=1,
        current_source="I bought a new car today.",
    )

    assert response.valid[0].candidate["evidence"] == "I bought a new car today"
    assert response.valid[0].repair_quality is RepairQuality.SAFE_RECONSTRUCTION


def test_missing_evidence_requires_llm_only_when_content_is_not_literal():
    response = assess_response(
        [{
            "type": "fact",
            "content": "recently purchased a vehicle",
        }],
        attempt=1,
        current_source="I bought a new car today.",
    )

    assert response.repairable[0].reason == "missing_evidence"
    assert response.needs_full_retry is True


def test_isolated_wrong_source_evidence_is_hard_invalid_but_does_not_retry():
    response = assess_response(
        [
            {
                "type": "fact",
                "content": "bought a car",
                "evidence": "I bought a car",
            },
            {
                "type": "fact",
                "content": "owns a dog",
                "evidence": "I own a dog",
            },
        ],
        attempt=1,
        current_source="I bought a car",
        previous_context="I own a dog",
    )

    assert len(response.valid) == 1
    assert response.hard_invalid[0].reason == "previous_context_leak"
    assert response.unusable_rate == 0.5
    assert response.needs_full_retry is False


def test_more_than_half_unusable_triggers_full_retry():
    response = assess_response(
        [
            {"type": "fact", "content": "car", "evidence": "bought a car"},
            {"type": "fact"},
            None,
        ],
        attempt=1,
        current_source="I bought a car",
    )

    assert len(response.valid) == 1
    assert response.unusable_rate == pytest.approx(2 / 3)
    assert response.needs_full_retry is True


def test_validated_dedup_prefers_grounded_candidate_over_repaired_candidate():
    first = assess_response(
        [{
            "type": "fact",
            "content": "I bought a car",
            "evidence": "unsupported paraphrase",
        }],
        attempt=1,
        current_source="I bought a car",
    ).valid[0]
    second = assess_response(
        [{
            "type": "fact",
            "content": "I bought a car",
            "evidence": "I bought a car",
        }],
        attempt=2,
        current_source="I bought a car",
    ).valid[0]

    winners = deduplicate_validated([first, second])

    assert winners == [second]
    assert first.disposition is CandidateDisposition.VALIDATED_DUPLICATE


def test_validated_type_disagreement_prefers_non_other_then_position():
    response = assess_response(
        [
            {"content": "I like apples", "evidence": "I like apples"},
            {
                "type": "preference",
                "content": "I like apples",
                "evidence": "I like apples",
            },
        ],
        attempt=1,
        current_source="I like apples",
        allowed_types={"preference"},
    )

    winners = deduplicate_validated(response.valid)

    assert winners[0].candidate["type"] == "preference"
