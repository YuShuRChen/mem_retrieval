"""Executable contract for deferred-ingestion failure classification."""

import pytest

from src.evaluations.ingestion.failure_policy import (
    FailureDisposition,
    classify_case_failure,
)
from src.evaluations.ingestion.errors import (
    FatalIngestionRunError,
    LLMClientCreationError,
)
from src.llm.errors import (
    LLMAuthenticationError,
    LLMConnectionError,
    LLMRateLimitError,
    LLMTimeoutError,
)
from src.methods.tag_graph.ingestion.errors import StructuralResponseError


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
    from src.evaluations.ingestion.retry import is_transient_exception

    error = StructuralResponseError("invalid mappings after retries")

    assert is_transient_exception(error) is False
    assert (
        classify_case_failure(error)
        is FailureDisposition.DEFER_CASE
    )


def test_unknown_exception_defaults_to_terminal():
    disposition = classify_case_failure(
        UnknownCaseError("unexpected local failure")
    )

    assert disposition is FailureDisposition.TERMINAL_CASE


def test_fatal_classification_has_precedence():
    error = LLMAuthenticationError("authentication failed")

    assert (
        classify_case_failure(error)
        is FailureDisposition.FATAL_RUN
    )
