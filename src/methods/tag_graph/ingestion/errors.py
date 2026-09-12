class IngestionResponseError(ValueError):
    """Raised when parsed JSON violates a TagGraph ingestion-stage contract."""


# Compatibility alias
StructuralResponseError = IngestionResponseError


class IngestionInvariantError(ValueError):
    """A deterministic local invariant failure that cannot improve on retry."""


class GroupResolutionError(IngestionInvariantError):
    """Raised when group resolution preflight or orchestration is invalid."""


class GroupResolutionCapacityError(GroupResolutionError):
    """A valid group cannot fit the configured Pass-4 request budget."""
