"""Executable contract for deferred-ingestion failure classification."""

import pytest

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


pytestmark = pytest.mark.xfail(
    strict=True,
    reason="Failure disposition policy will be implemented in Stage 2",
)


def _policy_api():
    from src.evaluations.ingestion.failure_policy import (
        FailureDisposition,
        classify_case_failure,
    )

    return FailureDisposition, classify_case_failure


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
    FailureDisposition, classify_case_failure = _policy_api()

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
    FailureDisposition, classify_case_failure = _policy_api()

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
    FailureDisposition, classify_case_failure = _policy_api()

    assert (
        classify_case_failure(error)
        is FailureDisposition.FATAL_RUN
    )


def test_structural_failure_is_deferred_but_not_immediately_transient():
    from src.evaluations.ingestion.retry import is_transient_exception

    FailureDisposition, classify_case_failure = _policy_api()
    error = StructuralResponseError("invalid mappings after retries")

    assert is_transient_exception(error) is False
    assert (
        classify_case_failure(error)
        is FailureDisposition.DEFER_CASE
    )
