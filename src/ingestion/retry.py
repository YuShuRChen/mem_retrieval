"""Case-level retry helpers for ingestion."""

import re
import time
from dataclasses import dataclass
from typing import Callable

from src.ingestion.contracts import IngestionCaseResult


@dataclass(frozen=True)
class CaseRetryConfig:
    max_attempts: int = 3
    initial_wait_seconds: float = 15.0
    backoff_multiplier: float = 2.0
    max_wait_seconds: float = 30.0

    def __post_init__(self):
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        if self.initial_wait_seconds <= 0:
            raise ValueError("initial_wait_seconds must be positive")
        if self.backoff_multiplier <= 0:
            raise ValueError("backoff_multiplier must be positive")
        if self.max_wait_seconds <= 0:
            raise ValueError("max_wait_seconds must be positive")


def run_case_with_retry(
    operation: Callable[[], IngestionCaseResult],
    *,
    case_id: str,
    config: CaseRetryConfig,
    is_transient_fn: Callable[[Exception], bool],
    sleep_fn: Callable[[float], None] = time.sleep,
    on_attempt: Callable[[int, int], None] = None,
    on_retry: Callable[[int, Exception, float], None] = None,
) -> IngestionCaseResult:
    """Run a single case ingestion with exponential backoff on transient errors."""
    attempt = 0
    while True:
        attempt += 1
        if on_attempt:
            # Propagate callback errors to caller if they fail
            on_attempt(attempt, config.max_attempts)
            
        try:
            return operation()
        except Exception as exc:
            is_transient = is_transient_fn(exc)
            if not is_transient or attempt >= config.max_attempts:
                raise exc
                
            wait_time = min(
                config.max_wait_seconds,
                config.initial_wait_seconds * (config.backoff_multiplier ** (attempt - 1))
            )
            
            if on_retry:
                on_retry(attempt, exc, wait_time)
                
            sleep_fn(wait_time)


def is_transient_exception(exc: Exception) -> bool:
    from src.llm.errors import LLMTransientError, LLMAuthenticationError
    import json
    
    # 1. Reject authentication and permanent LLM errors
    if isinstance(exc, LLMAuthenticationError):
        return False
    # 2. Allow typed LLM transient errors
    if isinstance(exc, LLMTransientError):
        return True
    # 3. Reject local programming/structural/validation errors
    if isinstance(exc, (TypeError, ValueError, KeyError, AttributeError, json.JSONDecodeError, FileNotFoundError)):
        return False
    # 4. Check for known transient string match in connection/IO errors
    if isinstance(exc, (IOError, OSError, ConnectionError, RuntimeError)):
        exc_str = str(exc).lower()
        transient_phrases = [
            "rate limit",
            "timeout",
            "time-out",
            "resource exhausted",
            "connection error",
            "service unavailable",
        ]
        transient_status = re.search(
            r"(?<!\d)(?:408|503|504)(?!\d)",
            exc_str,
        )
        return (
            any(phrase in exc_str for phrase in transient_phrases)
            or transient_status is not None
        )
    return False
