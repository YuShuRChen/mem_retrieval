"""Thread-safe adaptive limits for concurrent provider requests."""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any, Callable

from src.llm.base import LLMClient, LLMResponse

CHAT_FRAMING_TOKEN_ALLOWANCE = 32
DEFAULT_PROMPT_BYTES_PER_TOKEN = 1.0


class RequestOutcome(str, Enum):
    """Provider result categories relevant to admission control."""

    SUCCESS = "success"
    OVERLOAD = "overload"
    TRANSPORT_FAILURE = "transport_failure"
    NEUTRAL_FAILURE = "neutral_failure"


def classify_request_outcome(error: BaseException | None) -> RequestOutcome:
    """Classify a raw provider exception without changing retry semantics.

    The limiter must not treat normal slow successful generations as overload.
    Explicit capacity signals are the only reason for a multiplicative
    decrease; transport failures receive a smaller, bounded decrease.
    """

    if error is None:
        return RequestOutcome.SUCCESS

    type_name = type(error).__name__.lower()
    text = f"{type_name} {error}".lower()
    if type_name in {
        "apitimeouterror",
        "apitimeout",
        "apiconnectionerror",
        "apiconnection",
        "deadlineexceeded",
    }:
        return RequestOutcome.TRANSPORT_FAILURE

    status_code = getattr(error, "status_code", None)
    if status_code is None:
        status_code = getattr(getattr(error, "response", None), "status_code", None)
    if status_code is None:
        status_code = getattr(error, "code", None)
        if callable(status_code):
            try:
                status_code = status_code()
            except Exception:
                status_code = None
    if isinstance(status_code, int) and not isinstance(status_code, bool):
        if int(status_code) in (429, 500, 502, 503, 504):
            return RequestOutcome.OVERLOAD

    if type_name in {
        "ratelimiterror",
        "resourceexhausted",
        "serviceunavailable",
        "internalservererror",
        "internalserver",
    }:
        return RequestOutcome.OVERLOAD
    if any(marker in text for marker in (
        "rate limit",
        "ratelimit",
        "resourceexhausted",
        "resource exhausted",
        "service unavailable",
        "overloaded",
        "server overloaded",
    )):
        return RequestOutcome.OVERLOAD
    if any(marker in text for marker in (
        "timeout",
        "connection",
        "connectionerror",
        "apiconnection",
        "deadline exceeded",
    )):
        return RequestOutcome.TRANSPORT_FAILURE
    return RequestOutcome.NEUTRAL_FAILURE


def estimate_request_tokens(
    prompt: object,
    max_tokens: object,
    *,
    prompt_bytes_per_token: float = DEFAULT_PROMPT_BYTES_PER_TOKEN,
) -> int:
    """Return a bounded prompt-plus-output reservation for admission control.

    ``prompt_bytes_per_token`` is deliberately an admission-control setting,
    not a generation setting.  A value of one retains the byte-level upper
    bound used historically.  Larger calibrated values remain conservative
    for the selected corpus while allowing the limiter to reflect the
    provider-reported prompt-token distribution.  The full requested output
    allowance is always reserved.
    """

    if type(max_tokens) is not int or max_tokens < 1:
        raise ValueError("max_tokens must be a positive integer")
    if (
        not isinstance(prompt_bytes_per_token, (int, float))
        or isinstance(prompt_bytes_per_token, bool)
        or not math.isfinite(float(prompt_bytes_per_token))
        or prompt_bytes_per_token < 1
    ):
        raise ValueError(
            "prompt_bytes_per_token must be a finite number at least one"
        )

    def content_length(value: object) -> int:
        if isinstance(value, str):
            return len(value.encode("utf-8"))
        if isinstance(value, Mapping):
            return sum(content_length(item) for item in value.values())
        if isinstance(value, Sequence):
            return sum(content_length(item) for item in value)
        return len(str(value).encode("utf-8"))

    # Start from UTF-8 bytes so non-ASCII input remains represented.  The
    # configured corpus calibration is intentionally separate from the full
    # requested output reservation below.
    return (
        max(1, math.ceil(content_length(prompt) / prompt_bytes_per_token))
        + CHAT_FRAMING_TOKEN_ALLOWANCE
        + max_tokens
    )


@dataclass(frozen=True)
class RequestLimiterSnapshot:
    sequence: int
    current_limit: int
    max_limit: int
    active_requests: int
    active_context_tokens: int
    context_token_budget: int
    successful_requests: int
    overload_events: int
    transport_failure_events: int
    limit_increases: int
    limit_decreases: int
    last_adjustment: str | None


class AdaptiveRequestLimiter:
    """Bound concurrent requests and their aggregate estimated context.

    Successes slowly raise the request-count ceiling up to ``max_limit``.
    Explicit overload errors can reduce it, but reductions are rate-limited so
    one burst cannot repeatedly halve capacity. Successful latency is recorded
    for observability but never treated as an overload signal.
    The token budget remains a hard boundary for the reservation estimate.
    """

    def __init__(
        self,
        *,
        initial_limit: int,
        max_limit: int,
        context_token_budget: int,
        increase_after_successes: int = 24,
        decrease_latency_seconds: float | None = None,
        decrease_cooldown_seconds: float = 60.0,
    ) -> None:
        for name, value in (
            ("initial_limit", initial_limit),
            ("max_limit", max_limit),
            ("context_token_budget", context_token_budget),
            ("increase_after_successes", increase_after_successes),
        ):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if initial_limit > max_limit:
            raise ValueError("initial_limit must not exceed max_limit")
        # Retain the former configuration parameter for existing deployment
        # manifests.  It is deliberately ignored: successful latency is no
        # longer a congestion signal.
        if decrease_latency_seconds is not None and (
            not isinstance(decrease_latency_seconds, (int, float))
            or isinstance(decrease_latency_seconds, bool)
            or not math.isfinite(float(decrease_latency_seconds))
            or decrease_latency_seconds <= 0
        ):
            raise ValueError(
                "decrease_latency_seconds must be a positive finite number"
            )
        for name, value in (("decrease_cooldown_seconds", decrease_cooldown_seconds),):
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(float(value))
                or value <= 0
            ):
                raise ValueError(f"{name} must be a positive finite number")

        self._current_limit = initial_limit
        self._max_limit = max_limit
        self._context_token_budget = context_token_budget
        self._increase_after_successes = increase_after_successes
        self._decrease_cooldown_seconds = float(decrease_cooldown_seconds)
        self._active_requests = 0
        self._active_context_tokens = 0
        self._successes_since_increase = 0
        self._last_decrease_monotonic: float | None = None
        self._successful_requests = 0
        self._overload_events = 0
        self._transport_failure_events = 0
        self._limit_increases = 0
        self._limit_decreases = 0
        self._last_adjustment: str | None = None
        self._next_sequence = 0
        self._condition = threading.Condition()

    def acquire(self, *, estimated_tokens: int) -> int:
        if type(estimated_tokens) is not int or estimated_tokens < 1:
            raise ValueError("estimated_tokens must be a positive integer")
        reservation = min(estimated_tokens, self._context_token_budget)
        with self._condition:
            while (
                self._active_requests >= self._current_limit
                or self._active_context_tokens + reservation
                > self._context_token_budget
            ):
                self._condition.wait()
            self._active_requests += 1
            self._active_context_tokens += reservation
        return reservation

    def release(
        self,
        *,
        reservation: int,
        outcome: RequestOutcome,
        elapsed_seconds: float,
        record_outcome: bool = True,
    ) -> str | None:
        if type(reservation) is not int or reservation < 1:
            raise ValueError("reservation must be a positive integer")
        with self._condition:
            self._active_requests -= 1
            self._active_context_tokens -= reservation
            if self._active_requests < 0 or self._active_context_tokens < 0:
                raise RuntimeError("Request limiter released an unknown lease")
            adjustment = None
            if record_outcome:
                now = time.monotonic()
                cooldown_elapsed = (
                    self._last_decrease_monotonic is None
                    or now - self._last_decrease_monotonic
                    >= self._decrease_cooldown_seconds
                )
                if outcome is RequestOutcome.OVERLOAD:
                    self._overload_events += 1
                elif outcome is RequestOutcome.TRANSPORT_FAILURE:
                    self._transport_failure_events += 1

                if outcome in {
                    RequestOutcome.OVERLOAD,
                    RequestOutcome.TRANSPORT_FAILURE,
                }:
                    # A provider-capacity signal invalidates prior growth
                    # credit even if the limit is already one or a recent
                    # decrease is still in its cooldown window.
                    self._successes_since_increase = 0

                if outcome is RequestOutcome.OVERLOAD and cooldown_elapsed:
                    reduced_limit = max(1, self._current_limit // 2)
                    if reduced_limit < self._current_limit:
                        self._current_limit = reduced_limit
                        self._last_decrease_monotonic = now
                        self._limit_decreases += 1
                        adjustment = "decrease_overload"
                elif (
                    outcome is RequestOutcome.TRANSPORT_FAILURE
                    and cooldown_elapsed
                ):
                    reduced_limit = max(1, self._current_limit - 1)
                    if reduced_limit < self._current_limit:
                        self._current_limit = reduced_limit
                        self._last_decrease_monotonic = now
                        self._limit_decreases += 1
                        adjustment = "decrease_transport_failure"
                elif outcome is RequestOutcome.SUCCESS:
                    self._successful_requests += 1
                    self._successes_since_increase += 1
                    if (
                        self._successes_since_increase
                        >= self._increase_after_successes
                        and self._current_limit < self._max_limit
                    ):
                        self._current_limit += 1
                        self._successes_since_increase = 0
                        self._limit_increases += 1
                        adjustment = "increase_successes"
                if adjustment is not None:
                    self._last_adjustment = adjustment
            self._condition.notify_all()
            return adjustment

    def snapshot(self) -> RequestLimiterSnapshot:
        with self._condition:
            # Assigned while holding the lock that serializes state changes,
            # so sequence order matches the true order snapshots were taken
            # in, even if the threads that captured them write them out of
            # order later.
            self._next_sequence += 1
            return RequestLimiterSnapshot(
                sequence=self._next_sequence,
                current_limit=self._current_limit,
                max_limit=self._max_limit,
                active_requests=self._active_requests,
                active_context_tokens=self._active_context_tokens,
                context_token_budget=self._context_token_budget,
                successful_requests=self._successful_requests,
                overload_events=self._overload_events,
                transport_failure_events=self._transport_failure_events,
                limit_increases=self._limit_increases,
                limit_decreases=self._limit_decreases,
                last_adjustment=self._last_adjustment,
            )


class LimitedLLMClient(LLMClient):
    """Delegate an LLM client through one shared adaptive request limiter."""

    def __init__(
        self,
        client: LLMClient,
        limiter: AdaptiveRequestLimiter,
        *,
        prompt_bytes_per_token: float = DEFAULT_PROMPT_BYTES_PER_TOKEN,
        on_snapshot: Callable[[RequestLimiterSnapshot], None] | None = None,
    ) -> None:
        # Validate at construction, before any worker starts provider traffic.
        estimate_request_tokens(
            "", 1, prompt_bytes_per_token=prompt_bytes_per_token
        )
        self._client = client
        self._limiter = limiter
        self._prompt_bytes_per_token = float(prompt_bytes_per_token)
        self._on_snapshot = on_snapshot

    @property
    def model_name(self) -> str:
        return self._client.model_name

    def generate(self, prompt: Any, **kwargs: Any) -> LLMResponse:
        max_tokens = kwargs.get("max_tokens", 2048)
        admission_started = time.monotonic()
        reservation = self._limiter.acquire(
            estimated_tokens=estimate_request_tokens(
                prompt,
                max_tokens,
                prompt_bytes_per_token=self._prompt_bytes_per_token,
            )
        )
        queue_wait_seconds = time.monotonic() - admission_started
        error: BaseException | None = None
        started: float | None = None
        # Started immediately before the provider call, after the
        # status-file write above, so persistent-volume I/O latency is never
        # attributed to the provider and cannot trigger backoff on its own.
        try:
            self._publish_snapshot()
            started = time.monotonic()
            response = self._client.generate(prompt, **kwargs)
        except BaseException as caught:
            error = caught
            raise
        finally:
            provider_elapsed_seconds = (
                0.0 if started is None else time.monotonic() - started
            )
            adjustment = self._limiter.release(
                reservation=reservation,
                outcome=classify_request_outcome(error),
                elapsed_seconds=provider_elapsed_seconds,
                record_outcome=started is not None,
            )
            if error is not None:
                for name, value in (
                    ("queue_wait_seconds", queue_wait_seconds),
                    ("provider_elapsed_seconds", provider_elapsed_seconds),
                    ("limiter_reservation_tokens", reservation),
                    ("limiter_adjustment", adjustment),
                ):
                    try:
                        setattr(error, name, value)
                    except Exception:
                        pass
            self._publish_snapshot()

        return replace(
            response,
            queue_wait_seconds=queue_wait_seconds,
            provider_elapsed_seconds=provider_elapsed_seconds,
            limiter_reservation_tokens=reservation,
            limiter_adjustment=adjustment,
        )

    def _publish_snapshot(self) -> None:
        if self._on_snapshot is None:
            return
        try:
            self._on_snapshot(self._limiter.snapshot())
        except Exception:
            # Observability must never make a provider request fail.
            return
