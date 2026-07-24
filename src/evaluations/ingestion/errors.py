"""Errors raised by benchmark ingestion orchestration."""


class FatalIngestionRunError(RuntimeError):
    """Raised when case execution requires the entire ingestion run to stop."""
