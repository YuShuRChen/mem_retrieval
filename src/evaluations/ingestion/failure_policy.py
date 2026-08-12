"""Classify exhausted ingestion case failures for deferred scheduling."""

from __future__ import annotations

from enum import Enum

from src.evaluations.ingestion.errors import (
    DeferredRetryLimitError,
    is_fatal_ingestion_exception,
)
from src.evaluations.ingestion.retry import is_transient_exception
from src.methods.tag_graph.ingestion.errors import (
    StructuralResponseError,
)
from src.methods.tag_graph.ingestion.extraction_contracts import ExtractionFailure


class FailureDisposition(Enum):
    DEFER_CASE = "defer_case"
    TERMINAL_CASE = "terminal_case"
    FATAL_RUN = "fatal_run"


def classify_case_failure(error: Exception) -> FailureDisposition:
    """Classify a failed case after immediate retries are exhausted."""

    if is_fatal_ingestion_exception(error):
        return FailureDisposition.FATAL_RUN
    if isinstance(error, DeferredRetryLimitError):
        return FailureDisposition.TERMINAL_CASE
    if isinstance(error, ExtractionFailure):
        return FailureDisposition.TERMINAL_CASE
    if isinstance(error, StructuralResponseError):
        return FailureDisposition.DEFER_CASE
    if is_transient_exception(error):
        return FailureDisposition.DEFER_CASE
    return FailureDisposition.TERMINAL_CASE
