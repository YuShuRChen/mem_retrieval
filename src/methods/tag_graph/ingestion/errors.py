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


class GroupResolutionClosedSetConflictError(GroupResolutionError):
    """Pass 4 reports that the supplied paths cannot encode a faithful result."""

    def __init__(self, message: str, **details):
        self.code = "closed_set_conflict"
        self.details = details
        super().__init__(message)


class GroupResolutionValidationError(IngestionResponseError):
    """Structured validation issue from one model-produced Pass-4 response."""

    def __init__(self, code: str, message: str, **details):
        self.code = code
        self.details = details
        super().__init__(message)


class MappingValidationError(IngestionResponseError):
    """Structured validation issue from one model-produced Pass-3 mapping."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        candidate_id: str | None = None,
        rejected_tag: object = None,
        **details,
    ):
        self.code = code
        self.candidate_id = candidate_id
        self.rejected_tag = rejected_tag
        self.details = details
        super().__init__(message)
