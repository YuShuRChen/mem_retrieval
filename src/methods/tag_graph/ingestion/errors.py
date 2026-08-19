class IngestionResponseError(ValueError):
    """Raised when parsed JSON violates a TagGraph ingestion-stage contract."""


# Compatibility alias
StructuralResponseError = IngestionResponseError


class GroupResolutionError(IngestionResponseError):
    """Raised when group resolution preflight checks, validation, or orchestration fails."""
