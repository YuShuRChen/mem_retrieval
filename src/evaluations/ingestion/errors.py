"""Errors raised by benchmark ingestion orchestration."""


class FatalIngestionRunError(RuntimeError):
    """Raised when case execution requires the entire ingestion run to stop."""


class LLMClientCreationError(FatalIngestionRunError):
    """Raised when an ingestion worker's provider client cannot be created."""


def is_fatal_ingestion_exception(error: BaseException) -> bool:
    """Classify exceptions that must terminate the entire ingestion run."""

    from src.llm.errors import LLMAuthenticationError
    from src.methods.tag_graph.ingestion.circuit_breaker import FatalRunError

    if isinstance(
        error,
        (
            FatalIngestionRunError,
            FatalRunError,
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
