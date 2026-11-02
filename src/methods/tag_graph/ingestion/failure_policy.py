"""Classify TagGraph ingestion failures for generic scheduling."""

from __future__ import annotations

from src.ingestion.contracts import FailureDisposition
from src.ingestion.errors import (
    CaseNeedsInterventionError,
    DeferredRetryLimitError,
    is_fatal_ingestion_exception,
)
from src.ingestion.retry import is_transient_exception
from src.methods.tag_graph.ingestion.errors import (
    IngestionInvariantError,
    StructuralResponseError,
)
from src.methods.tag_graph.ingestion.extraction_contracts import ExtractionFailure
from src.methods.tag_graph.ingestion.circuit_breaker import FatalRunError


def classify_case_failure(
    error: Exception,
    *,
    retry_extraction_failures: bool = False,
) -> FailureDisposition:
    """Classify a failed case after immediate retries are exhausted."""

    if is_fatal_ingestion_exception(error) or isinstance(error, FatalRunError):
        return FailureDisposition.FATAL_RUN
    if isinstance(
        error,
        (CaseNeedsInterventionError, DeferredRetryLimitError),
    ):
        return FailureDisposition.TERMINAL_CASE
    if isinstance(error, ExtractionFailure):
        if error.recovery_exhausted:
            return FailureDisposition.TERMINAL_CASE
        # An exhausted extraction response is not a local-data error.  When a
        # run is explicitly configured to keep retrying failed cases, defer it
        # so the scheduler can make a fresh request after backoff.
        return (
            FailureDisposition.DEFER_CASE
            if retry_extraction_failures
            else FailureDisposition.TERMINAL_CASE
        )
    if isinstance(error, IngestionInvariantError):
        return FailureDisposition.TERMINAL_CASE
    if isinstance(error, StructuralResponseError):
        return FailureDisposition.DEFER_CASE
    if is_transient_exception(error):
        return FailureDisposition.DEFER_CASE
    return FailureDisposition.TERMINAL_CASE
