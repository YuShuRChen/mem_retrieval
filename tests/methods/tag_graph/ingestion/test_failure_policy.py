"""Executable contract for deferred-ingestion failure classification."""

import pytest

from src.methods.tag_graph.ingestion.failure_policy import (
    FailureDisposition,
    classify_case_failure,
)
from src.ingestion.errors import (
    CaseNeedsInterventionError,
    DeferredRetryLimitError,
    FatalIngestionRunError,
    LLMClientCreationError,
)
from src.llm.errors import (
    LLMAuthenticationError,
    LLMConnectionError,
    LLMRateLimitError,
    LLMTimeoutError,
)
from src.methods.tag_graph.ingestion.errors import (
    GroupResolutionClosedSetConflictError,
    GroupResolutionError,
    StructuralResponseError,
)
from src.methods.tag_graph.ingestion.extraction_contracts import ExtractionFailure


class UnknownCaseError(Exception):
    pass


@pytest.mark.parametrize(
    "error",
    [
        LLMRateLimitError("rate limit"),
        LLMTimeoutError("timeout"),
        LLMConnectionError("connection error"),
        StructuralResponseError("invalid mappings after retries"),
        OSError("503 service unavailable"),
    ],
)
def test_recoverable_errors_are_deferred(error):
    assert (
        classify_case_failure(error)
        is FailureDisposition.DEFER_CASE
    )


@pytest.mark.parametrize(
    "error",
    [
        TypeError("unexpected local type"),
        KeyError("missing case field"),
        ValueError("invalid benchmark case"),
        FileNotFoundError("missing local case file"),
    ],
)
def test_deterministic_case_errors_are_terminal(error):
    assert (
        classify_case_failure(error)
        is FailureDisposition.TERMINAL_CASE
    )


@pytest.mark.parametrize(
    "error",
    [
        LLMAuthenticationError("invalid API key"),
        PermissionError("output directory is not writable"),
        LLMClientCreationError("unsupported provider"),
        FatalIngestionRunError("resume manifest mismatch"),
    ],
)
def test_run_wide_errors_are_fatal(error):
    assert (
        classify_case_failure(error)
        is FailureDisposition.FATAL_RUN
    )


def test_structural_failure_is_deferred_but_not_immediately_transient():
    from src.ingestion.retry import is_transient_exception

    error = StructuralResponseError("invalid mappings after retries")

    assert is_transient_exception(error) is False
    assert (
        classify_case_failure(error)
        is FailureDisposition.DEFER_CASE
    )


def test_local_group_resolution_invariant_is_terminal_not_deferred():
    error = GroupResolutionError("forged group key")

    assert classify_case_failure(error) is FailureDisposition.TERMINAL_CASE


def test_reported_closed_set_conflict_is_terminal_not_deferred():
    error = GroupResolutionClosedSetConflictError(
        "supplied paths cannot preserve both candidate meanings",
        candidate_ids=["u1", "u2"],
    )

    assert classify_case_failure(error) is FailureDisposition.TERMINAL_CASE


def test_unknown_exception_defaults_to_terminal():
    disposition = classify_case_failure(
        UnknownCaseError("unexpected local failure")
    )

    assert disposition is FailureDisposition.TERMINAL_CASE


def test_deferred_retry_limit_is_terminal_even_for_transient_last_error():
    error = DeferredRetryLimitError(
        case_id="case-1",
        max_attempts=3,
        last_error=LLMConnectionError("service unavailable"),
    )

    assert classify_case_failure(error) is FailureDisposition.TERMINAL_CASE


def test_needs_intervention_is_terminal_even_for_transient_last_error():
    error = CaseNeedsInterventionError(
        case_id="case-1",
        no_progress_attempts=8,
        progress_marker="completed_turns=12",
        blocked_identity="turn=t13;stage=mapping",
        last_error=LLMTimeoutError("unusable response"),
    )

    assert classify_case_failure(error) is FailureDisposition.TERMINAL_CASE


def test_exhausted_extraction_failure_is_terminal_not_deferred():
    error = ExtractionFailure(
        stage="pass_1_user_concepts",
        reason="zero_usable_candidates_after_validation",
        attempts=3,
        counts={"hard_invalid_count": 4},
    )

    assert error.retryable is False
    assert error.cacheable is True
    assert classify_case_failure(error) is FailureDisposition.TERMINAL_CASE


def test_exhausted_extraction_failure_is_deferred_when_retrying_until_complete():
    error = ExtractionFailure(
        stage="pass_1_user_concepts",
        reason="zero_usable_candidates_after_validation",
        attempts=3,
        counts={"hard_invalid_count": 4},
    )

    assert (
        classify_case_failure(error, retry_extraction_failures=True)
        is FailureDisposition.DEFER_CASE
    )


def test_fatal_classification_has_precedence():
    error = LLMAuthenticationError("authentication failed")

    assert (
        classify_case_failure(error)
        is FailureDisposition.FATAL_RUN
    )
