class LLMError(RuntimeError):
    """Base exception for failures involving an LLM request or response."""


class LLMResponseError(LLMError):
    """Base exception for unusable responses returned by an LLM."""


class LLMResponseParseError(LLMResponseError):
    """Raised when no valid JSON object can be decoded from an LLM response."""


class DuplicateJSONKeyError(LLMResponseParseError):
    """Raised before JSON decoding can silently discard a duplicate key."""


class LLMTransientError(LLMError):
    """Base exception for transient failures (e.g. rate limits, timeouts, temporary server issues)."""


class LLMAuthenticationError(LLMError):
    """Raised when the request fails due to invalid API keys, authentication, or quota issues."""


class LLMRateLimitError(LLMTransientError):
    """Raised when the LLM provider returns a rate limit or resource exhaustion error."""


class LLMTimeoutError(LLMTransientError):
    """Raised when the LLM provider request times out."""


class LLMConnectionError(LLMTransientError):
    """Raised when the connection to the LLM provider fails."""
