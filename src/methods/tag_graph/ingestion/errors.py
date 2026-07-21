class IngestionResponseError(ValueError):
    """Raised when parsed JSON violates a TagGraph ingestion-stage contract."""


# Compatibility alias
StructuralResponseError = IngestionResponseError
