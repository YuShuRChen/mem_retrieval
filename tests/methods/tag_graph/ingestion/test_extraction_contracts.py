from src.methods.tag_graph.ingestion.extraction_contracts import (
    CandidateAssessment,
    CandidateDisposition,
    EvidenceMatch,
    EvidenceSpan,
    EvidenceStatus,
    ExtractionDiagnostics,
    ExtractionFailure,
    ExtractionResult,
    ExtractionStatus,
)


def test_evidence_match_grounding_is_explicit():
    grounded = EvidenceMatch(
        status=EvidenceStatus.CURRENT_SOURCE,
        spans=(EvidenceSpan(0, 5, "hello"),),
        canonical_evidence="hello",
    )
    leaked = EvidenceMatch(status=EvidenceStatus.PREVIOUS_CONTEXT)

    assert grounded.grounded is True
    assert leaked.grounded is False


def test_diagnostics_cache_value_excludes_raw_assessments():
    diagnostics = ExtractionDiagnostics(
        raw_count=2,
        hard_invalid_count=1,
        assessments=[
            CandidateAssessment(
                temporary_id="r2",
                raw_index=1,
                raw={"secret-adjacent": "diagnostic input"},
                disposition=CandidateDisposition.HARD_INVALID,
            )
        ],
    )

    assert diagnostics.as_cache_dict() == {
        "raw_count": 2,
        "raw_duplicate_count": 0,
        "safe_repair_count": 0,
        "llm_repair_count": 0,
        "hard_invalid_count": 1,
        "full_retry_count": 0,
        "non_memory_tag_count": 0,
        "non_memory_labels": [],
        "rejected_count": 0,
        "recovery_outcome": None,
    }


def test_extraction_result_and_failure_encode_scheduler_semantics():
    result = ExtractionResult(
        status=ExtractionStatus.PARTIAL_SUCCESS,
        candidates=[{"type": "fact", "content": "x", "evidence": "x"}],
        diagnostics=ExtractionDiagnostics(rejected_count=1),
    )
    failure = ExtractionFailure(
        stage="pass_1",
        reason="zero_usable_candidates_after_validation",
        attempts=3,
        counts={"returned": 2, "valid": 0},
    )

    assert result.status is ExtractionStatus.PARTIAL_SUCCESS
    assert failure.retryable is False
    assert failure.cacheable is True
    assert failure.counts == {"returned": 2, "valid": 0}
