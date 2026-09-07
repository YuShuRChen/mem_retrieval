"""Thread-safe adaptive limits for concurrent provider requests."""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Callable

from src.llm.base import LLMClient, LLMResponse

CHAT_FRAMING_TOKEN_ALLOWANCE = 32


def estimate_request_tokens(prompt: object, max_tokens: object) -> int:
    """Return a conservative request-context estimate without a model tokenizer."""

    if type(max_tokens) is not int or max_tokens < 1:
        raise ValueError("max_tokens must be a positive integer")

    def content_length(value: object) -> int:
        if isinstance(value, str):
            return len(value.encode("utf-8"))
        if isinstance(value, Mapping):
            return sum(content_length(item) for item in value.values())
        if isinstance(value, Sequence):
            return sum(content_length(item) for item in value)
        return len(str(value).encode("utf-8"))

    # A character count undercounts multi-byte Unicode text, so it is not a
    # safe upper bound without a provider tokenizer. UTF-8 byte length is: a
    # byte-level BPE tokenizer can produce at most one token per byte. Account
    # separately for provider chat framing and special tokens, then reserve the
    # maximum requested output length.
    return (
        max(1, content_length(prompt))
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


class AdaptiveRequestLimiter:
    """Bound concurrent requests and their aggregate estimated context.

    Successes slowly raise the request-count ceiling up to ``max_limit``.
    Provider errors and sustained high latency can reduce it, but reductions are
    rate-limited so one slow in-flight batch cannot repeatedly halve capacity.
    The token budget remains a hard boundary for the reservation estimate.
    """

    def __init__(
        self,
        *,
        initial_limit: int,
        max_limit: int,
        context_token_budget: int,
        increase_after_successes: int = 24,
        decrease_latency_seconds: float = 45.0,
        slow_responses_before_decrease: int = 3,
        decrease_cooldown_seconds: float = 60.0,
    ) -> None:
        for name, value in (
            ("initial_limit", initial_limit),
            ("max_limit", max_limit),
            ("context_token_budget", context_token_budget),
            ("increase_after_successes", increase_after_successes),
            ("slow_responses_before_decrease", slow_responses_before_decrease),
        ):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if initial_limit > max_limit:
            raise ValueError("initial_limit must not exceed max_limit")
        for name, value in (
            ("decrease_latency_seconds", decrease_latency_seconds),
            ("decrease_cooldown_seconds", decrease_cooldown_seconds),
        ):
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
        self._decrease_latency_seconds = float(decrease_latency_seconds)
        self._slow_responses_before_decrease = slow_responses_before_decrease
        self._decrease_cooldown_seconds = float(decrease_cooldown_seconds)
        self._active_requests = 0
        self._active_context_tokens = 0
        self._successes_since_increase = 0
        self._slow_responses_since_decrease = 0
        self._last_decrease_monotonic: float | None = None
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
        succeeded: bool,
        elapsed_seconds: float,
        record_outcome: bool = True,
    ) -> None:
        if type(reservation) is not int or reservation < 1:
            raise ValueError("reservation must be a positive integer")
        with self._condition:
            self._active_requests -= 1
            self._active_context_tokens -= reservation
            if self._active_requests < 0 or self._active_context_tokens < 0:
                raise RuntimeError("Request limiter released an unknown lease")
            if record_outcome:
                now = time.monotonic()
                is_slow = elapsed_seconds > self._decrease_latency_seconds
                if is_slow:
                    self._slow_responses_since_decrease += 1
                elif succeeded:
                    self._slow_responses_since_decrease = 0

                congestion_detected = (
                    not succeeded
                    or self._slow_responses_since_decrease
                    >= self._slow_responses_before_decrease
                )
                cooldown_elapsed = (
                    self._last_decrease_monotonic is None
                    or now - self._last_decrease_monotonic
                    >= self._decrease_cooldown_seconds
                )
                if congestion_detected and cooldown_elapsed:
                    self._current_limit = max(1, self._current_limit // 2)
                    self._successes_since_increase = 0
                    self._slow_responses_since_decrease = 0
                    self._last_decrease_monotonic = now
                elif not is_slow and not congestion_detected:
                    self._successes_since_increase += 1
                    if (
                        self._successes_since_increase
                        >= self._increase_after_successes
                        and self._current_limit < self._max_limit
                    ):
                        self._current_limit += 1
                        self._successes_since_increase = 0
            self._condition.notify_all()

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
            )


class LimitedLLMClient(LLMClient):
    """Delegate an LLM client through one shared adaptive request limiter."""

    def __init__(
        self,
        client: LLMClient,
        limiter: AdaptiveRequestLimiter,
        *,
        on_snapshot: Callable[[RequestLimiterSnapshot], None] | None = None,
    ) -> None:
        self._client = client
        self._limiter = limiter
        self._on_snapshot = on_snapshot

    @property
    def model_name(self) -> str:
        return self._client.model_name

    def generate(self, prompt: Any, **kwargs: Any) -> LLMResponse:
        max_tokens = kwargs.get("max_tokens", 2048)
        reservation = self._limiter.acquire(
            estimated_tokens=estimate_request_tokens(prompt, max_tokens)
        )
        succeeded = False
        started: float | None = None
        # Started immediately before the provider call, after the
        # status-file write above, so persistent-volume I/O latency is never
        # attributed to the provider and cannot trigger backoff on its own.
        try:
            self._publish_snapshot()
            started = time.monotonic()
            response = self._client.generate(prompt, **kwargs)
            succeeded = True
            return response
        finally:
            self._limiter.release(
                reservation=reservation,
                succeeded=succeeded,
                elapsed_seconds=(
                    0.0 if started is None else time.monotonic() - started
                ),
                record_outcome=started is not None,
            )
            self._publish_snapshot()

    def _publish_snapshot(self) -> None:
        if self._on_snapshot is None:
            return
        try:
            self._on_snapshot(self._limiter.snapshot())
        except Exception:
            # Observability must never make a provider request fail.
            return
