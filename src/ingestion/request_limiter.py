"""Thread-safe adaptive limits for concurrent provider requests."""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from src.llm.base import LLMClient, LLMResponse


def estimate_request_tokens(prompt: object, max_tokens: object) -> int:
    """Return a conservative request-context estimate without a model tokenizer."""

    if type(max_tokens) is not int or max_tokens < 1:
        raise ValueError("max_tokens must be a positive integer")

    def content_length(value: object) -> int:
        if isinstance(value, str):
            return len(value)
        if isinstance(value, Mapping):
            return sum(content_length(item) for item in value.values())
        if isinstance(value, Sequence):
            return sum(content_length(item) for item in value)
        return len(str(value))

    # Four characters/token is the conventional estimate for English text. A
    # provider request also reserves its maximum output length.
    return max(1, math.ceil(content_length(prompt) / 4)) + max_tokens


@dataclass(frozen=True)
class RequestLimiterSnapshot:
    current_limit: int
    max_limit: int
    active_requests: int
    active_context_tokens: int
    context_token_budget: int


class AdaptiveRequestLimiter:
    """Bound concurrent requests and their aggregate estimated context.

    Successes slowly raise the request-count ceiling up to ``max_limit``.
    Provider errors and sustained high latency reduce it immediately. The token
    budget remains a hard boundary regardless of the current count limit.
    """

    def __init__(
        self,
        *,
        initial_limit: int,
        max_limit: int,
        context_token_budget: int,
        increase_after_successes: int = 24,
        decrease_latency_seconds: float = 45.0,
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
        if (
            not isinstance(decrease_latency_seconds, (int, float))
            or isinstance(decrease_latency_seconds, bool)
            or not math.isfinite(float(decrease_latency_seconds))
            or decrease_latency_seconds <= 0
        ):
            raise ValueError(
                "decrease_latency_seconds must be a positive finite number"
            )

        self._current_limit = initial_limit
        self._max_limit = max_limit
        self._context_token_budget = context_token_budget
        self._increase_after_successes = increase_after_successes
        self._decrease_latency_seconds = float(decrease_latency_seconds)
        self._active_requests = 0
        self._active_context_tokens = 0
        self._successes_since_increase = 0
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
    ) -> None:
        if type(reservation) is not int or reservation < 1:
            raise ValueError("reservation must be a positive integer")
        with self._condition:
            self._active_requests -= 1
            self._active_context_tokens -= reservation
            if self._active_requests < 0 or self._active_context_tokens < 0:
                raise RuntimeError("Request limiter released an unknown lease")
            if not succeeded or elapsed_seconds > self._decrease_latency_seconds:
                self._current_limit = max(1, self._current_limit // 2)
                self._successes_since_increase = 0
            else:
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
            return RequestLimiterSnapshot(
                current_limit=self._current_limit,
                max_limit=self._max_limit,
                active_requests=self._active_requests,
                active_context_tokens=self._active_context_tokens,
                context_token_budget=self._context_token_budget,
            )


class LimitedLLMClient(LLMClient):
    """Delegate an LLM client through one shared adaptive request limiter."""

    def __init__(self, client: LLMClient, limiter: AdaptiveRequestLimiter) -> None:
        self._client = client
        self._limiter = limiter

    @property
    def model_name(self) -> str:
        return self._client.model_name

    def generate(self, prompt: Any, **kwargs: Any) -> LLMResponse:
        max_tokens = kwargs.get("max_tokens", 2048)
        reservation = self._limiter.acquire(
            estimated_tokens=estimate_request_tokens(prompt, max_tokens)
        )
        started = time.monotonic()
        try:
            response = self._client.generate(prompt, **kwargs)
        except Exception:
            self._limiter.release(
                reservation=reservation,
                succeeded=False,
                elapsed_seconds=time.monotonic() - started,
            )
            raise
        self._limiter.release(
            reservation=reservation,
            succeeded=True,
            elapsed_seconds=time.monotonic() - started,
        )
        return response
