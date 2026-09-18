"""Configuration settings for the TagGraph four-pass ingestion method."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from src.ingestion.contracts import CacheMode


@dataclass(frozen=True)
class FourPassIngestionSettings:
    """Method-specific configuration for TagGraph four-pass ingestion."""

    provider: str
    model: str
    cache_mode: CacheMode = CacheMode.DEFAULT

    provider_attempts: int = 3
    validation_attempts: int = 3
    model_context_limit: int = 65536
    model_output_limit: int = 32768

    source_identity: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.provider.strip():
            raise ValueError("provider is required")
        if not self.model.strip():
            raise ValueError("model is required")
        if self.provider_attempts < 1:
            raise ValueError("provider_attempts must be at least 1")
        if self.validation_attempts < 1:
            raise ValueError("validation_attempts must be at least 1")
        if self.model_context_limit <= 0:
            raise ValueError("model_context_limit must be a positive integer")
        if self.model_output_limit <= 0:
            raise ValueError("model_output_limit must be a positive integer")
