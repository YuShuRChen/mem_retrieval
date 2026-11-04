"""Errors raised by method-independent ingestion orchestration."""


class FatalIngestionRunError(RuntimeError):
    """Raised when case execution requires the entire ingestion run to stop."""


class CooperativeCancellationError(FatalIngestionRunError):
    """Raised when work stops because run cancellation was requested."""


class LLMClientCreationError(FatalIngestionRunError):
    """Raised when an ingestion worker's provider client cannot be created."""


class DeferredRetryLimitError(RuntimeError):
    """Raised when one case exhausts its bounded deferred retry budget."""

    def __init__(
        self,
        *,
        case_id: str,
        max_attempts: int,
        last_error: BaseException,
    ) -> None:
        self.case_id = case_id
        self.max_attempts = max_attempts
        self.last_error = last_error
        super().__init__(
            f"Case {case_id!r} exhausted {max_attempts} deferred retries; "
            f"last error: {type(last_error).__name__}: {last_error}"
        )


class CaseNeedsInterventionError(RuntimeError):
    """Raised when repeated model-output failures make no durable progress."""

    def __init__(
        self,
        *,
        case_id: str,
        no_progress_attempts: int,
        progress_marker: str | None,
        blocked_identity: str | None,
        last_error: BaseException,
    ) -> None:
        self.case_id = case_id
        self.no_progress_attempts = no_progress_attempts
        self.progress_marker = progress_marker
        self.blocked_identity = blocked_identity
        self.last_error = last_error
        location = (
            blocked_identity
            or progress_marker
            or "unknown durable boundary"
        )
        super().__init__(
            f"Case {case_id!r} needs intervention after "
            f"{no_progress_attempts} model-output retries without durable "
            f"progress at {location}; last error: "
            f"{type(last_error).__name__}: {last_error}"
        )


def is_fatal_ingestion_exception(error: BaseException) -> bool:
    """Classify exceptions that must terminate the entire ingestion run."""

    from src.llm.errors import LLMAuthenticationError, LLMTransientError

    # Typed transient failures have already passed the provider-specific
    # classifier.  Do not reclassify them as fatal based on status-code text.
    if isinstance(error, LLMTransientError):
        return False

    if isinstance(
        error,
        (
            FatalIngestionRunError,
            LLMAuthenticationError,
            PermissionError,
        ),
    ):
        return True

    text = f"{type(error).__name__} {error}".lower()
    fatal_markers = (
        "permission denied",
        "forbidden",
        "invalid provider",
        "unsupported provider",
        "insufficient quota",
        "insufficient_quota",
        "configuration error",
        " 403",
    )
    return any(marker in text for marker in fatal_markers)
