import json
import re
import time
import random
from typing import Callable, Union, List, Dict
from src.llm.base import LLMClient, LLMResponse
from src.llm.errors import (
    LLMError,
    LLMTransientError,
    LLMAuthenticationError,
    LLMRateLimitError,
    LLMTimeoutError,
    LLMConnectionError,
    LLMResponseParseError,
)

HTTP_TRANSIENT_CODES = ("429", "500", "502", "503", "504")

TRANSIENT_PHRASES = (
    "rate limit",
    "ratelimit",
    "timeout",
    "connection error",
    "apiconnectionerror",
    "apitimeouterror",
    "retryerror",
    "no healthy upstream",
    "service unavailable",
    "bad gateway",
    "internal server error",
    "deadlineexceeded",
    "resourceexhausted",
)


def is_transient_error_text(text: str) -> bool:
    text = text.lower()
    if any(phrase in text for phrase in TRANSIENT_PHRASES):
        return True
    return any(
        re.search(rf"\b{code}\b", text)
        for code in HTTP_TRANSIENT_CODES
    )


def is_authentication_error_text(text: str) -> bool:
    text = text.lower()
    auth_phrases = (
        "unauthorized",
        "unauthenticated",
        "invalid api key",
        "invalid_api_key",
        "insufficient_quota",
        "insufficient quota",
    )
    if any(phrase in text for phrase in auth_phrases):
        return True
    if re.search(r"\b401\b", text):
        return True
    return False


def is_empty_body_403(exc: Exception) -> bool:
    """Recognize a content-free gateway 403 without relaxing real denials.

    The NRP OpenAI-compatible endpoint has occasionally returned a bare 403
    after thousands of successful calls.  An explicit response body remains
    non-retryable because it may identify a real authentication, permission,
    policy, or quota failure.
    """

    response = getattr(exc, "response", None)
    status_code = getattr(exc, "status_code", None)
    if status_code is None:
        status_code = getattr(response, "status_code", None)
    if status_code != 403:
        return False

    body = getattr(exc, "body", None)
    response_text = getattr(response, "text", None)
    return body in (None, "", b"") and response_text in (None, "", b"")


def provider_status_code(exc: Exception) -> int | None:
    """Return a provider HTTP status without depending on one SDK's types."""

    response = getattr(exc, "response", None)
    for value in (
        getattr(exc, "status_code", None),
        getattr(exc, "code", None),
        getattr(response, "status_code", None),
    ):
        try:
            code = int(value)
        except (TypeError, ValueError):
            continue
        if 100 <= code <= 599:
            return code
    return None


def classify_provider_exception(exc: Exception) -> str:
    # Local validation or custom stage errors are non-retryable
    if isinstance(exc, (json.JSONDecodeError, ValueError, TypeError, LLMResponseParseError)):
        return "non_retryable"

    status_code = provider_status_code(exc)
    if status_code == 401:
        return "authentication"
    if status_code == 429 or (
        status_code is not None and 500 <= status_code <= 599
    ):
        return "transient"

    exc_type_name = type(exc).__name__
    
    # Specific SDK Exceptions
    if exc_type_name in ("APITimeoutError", "APITimeout", "DeadlineExceeded"):
        return "transient"
    if exc_type_name in ("APIConnectionError", "APIConnection"):
        return "transient"
    if exc_type_name in ("RateLimitError", "RateLimit", "ResourceExhausted"):
        return "transient"
    if exc_type_name in ("InternalServerError", "InternalServer"):
        return "transient"

    # A bare 403 from the provider gateway is retryable.  Responses with any
    # diagnostic body keep the existing strict, non-retryable behavior below.
    if is_empty_body_403(exc):
        return "transient"

    err_str = f"{exc} {exc_type_name}".lower()

    if is_authentication_error_text(err_str):
        return "authentication"

    if is_transient_error_text(err_str):
        return "transient"

    return "non_retryable"


def generate_with_provider_retry(
    llm: LLMClient,
    prompt: Union[str, List[Dict[str, str]]],
    *,
    temperature: float = 0.0,
    max_tokens: int = 4096,
    max_attempts: int = 6,
    sleep_fn: Callable[[float], None] = None,
    random_fn: Callable[[], float] = None,
    on_retry: Callable[[int, int, Exception, float], None] = None,
    on_attempt_start: Callable[[int, int], None] = None,
    on_attempt_success: Callable[
        [int, int, LLMResponse, float], None
    ] = None,
    on_attempt_error: Callable[
        [int, int, Exception, float, str, bool, float | None],
        None,
    ] = None,
) -> LLMResponse:
    if sleep_fn is None:
        sleep_fn = time.sleep

    if max_attempts <= 0:
        raise ValueError("max_attempts must be greater than 0")

    if random_fn is None:
        random_fn = random.random

    attempt = 0

    def preserve_request_timing(source: BaseException, target: BaseException) -> None:
        """Carry admission timing through a typed retry error wrapper."""

        for name in (
            "queue_wait_seconds",
            "provider_elapsed_seconds",
            "limiter_reservation_tokens",
            "limiter_adjustment",
        ):
            if hasattr(source, name):
                try:
                    setattr(target, name, getattr(source, name))
                except Exception:
                    pass

    while True:
        attempt += 1
        if on_attempt_start:
            on_attempt_start(attempt, max_attempts)
        attempt_started_at = time.monotonic()
        try:
            response = llm.generate(
                prompt,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            elapsed_seconds = time.monotonic() - attempt_started_at
            if on_attempt_success:
                on_attempt_success(
                    attempt,
                    max_attempts,
                    response,
                    elapsed_seconds,
                )
            return response
        except Exception as exc:
            elapsed_seconds = time.monotonic() - attempt_started_at
            classification = classify_provider_exception(exc)
            will_retry = (
                classification == "transient"
                and attempt < max_attempts
            )
            wait_seconds = None
            if will_retry:
                base_wait = min(60.0, float(2 ** attempt))
                jitter = random_fn() * 10.0
                wait_seconds = base_wait + jitter

            if on_attempt_error:
                on_attempt_error(
                    attempt,
                    max_attempts,
                    exc,
                    elapsed_seconds,
                    classification,
                    will_retry,
                    wait_seconds,
                )

            wrapped_exc = exc
            exc_type_name = type(exc).__name__
            err_str = f"{exc} {exc_type_name}".lower()

            if classification == "authentication":
                wrapped_exc = LLMAuthenticationError(str(exc))
                preserve_request_timing(exc, wrapped_exc)
                raise wrapped_exc from exc

            if classification == "non_retryable" or attempt >= max_attempts:
                if classification == "transient":
                    if "timeout" in err_str or "deadline" in err_str:
                        wrapped_exc = LLMTimeoutError(str(exc))
                    elif "rate limit" in err_str or "ratelimit" in err_str or "429" in err_str or "resource" in err_str:
                        wrapped_exc = LLMRateLimitError(str(exc))
                    elif "connection" in err_str:
                        wrapped_exc = LLMConnectionError(str(exc))
                    else:
                        wrapped_exc = LLMTransientError(str(exc))
                if wrapped_exc is not exc:
                    preserve_request_timing(exc, wrapped_exc)
                raise wrapped_exc from exc

            if on_retry:
                on_retry(attempt, max_attempts, exc, wait_seconds)

            sleep_fn(wait_seconds)
