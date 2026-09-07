from __future__ import annotations

import threading
import time
from datetime import datetime

import pytest

from src.ingestion.request_limiter import (
    AdaptiveRequestLimiter,
    CHAT_FRAMING_TOKEN_ALLOWANCE,
    LimitedLLMClient,
    estimate_request_tokens,
)
from src.llm.base import LLMClient, LLMResponse


class _Client(LLMClient):
    def __init__(self) -> None:
        self.calls = 0

    def generate(self, prompt, **_kwargs) -> LLMResponse:
        self.calls += 1
        return LLMResponse(
            prompt=prompt,
            text="{}",
            date=datetime.now().isoformat(),
        )


def test_estimate_includes_prompt_and_reserved_output_tokens() -> None:
    assert estimate_request_tokens("abcd", 10) == 14 + CHAT_FRAMING_TOKEN_ALLOWANCE
    assert estimate_request_tokens(
        [{"role": "user", "content": "abcdefgh"}], 10
    ) >= 18 + CHAT_FRAMING_TOKEN_ALLOWANCE


def test_estimate_uses_utf8_byte_length_for_multibyte_characters() -> None:
    # "é" is one character but two UTF-8 bytes; a character-based estimate
    # would understate the token ceiling for multilingual prompts.
    assert estimate_request_tokens("é", 10) == 12 + CHAT_FRAMING_TOKEN_ALLOWANCE


def test_context_budget_allows_only_one_oversized_request() -> None:
    limiter = AdaptiveRequestLimiter(
        initial_limit=2,
        max_limit=2,
        context_token_budget=10,
    )
    first = limiter.acquire(estimated_tokens=50)
    acquired_second = threading.Event()

    def acquire_second() -> None:
        limiter.acquire(estimated_tokens=50)
        acquired_second.set()

    thread = threading.Thread(target=acquire_second)
    thread.start()
    time.sleep(0.02)
    assert not acquired_second.is_set()

    limiter.release(reservation=first, succeeded=True, elapsed_seconds=1)
    thread.join(timeout=1)
    assert acquired_second.is_set()


def test_successes_increase_and_error_decreases_request_limit() -> None:
    limiter = AdaptiveRequestLimiter(
        initial_limit=1,
        max_limit=3,
        context_token_budget=100,
        increase_after_successes=2,
    )
    for _ in range(2):
        reservation = limiter.acquire(estimated_tokens=1)
        limiter.release(reservation=reservation, succeeded=True, elapsed_seconds=1)
    assert limiter.snapshot().current_limit == 2

    reservation = limiter.acquire(estimated_tokens=1)
    limiter.release(reservation=reservation, succeeded=False, elapsed_seconds=1)
    assert limiter.snapshot().current_limit == 1


def test_sustained_slow_responses_reduce_once_per_cooldown_window() -> None:
    limiter = AdaptiveRequestLimiter(
        initial_limit=4,
        max_limit=4,
        context_token_budget=100,
        slow_responses_before_decrease=3,
        decrease_cooldown_seconds=60,
    )

    for _ in range(2):
        reservation = limiter.acquire(estimated_tokens=1)
        limiter.release(reservation=reservation, succeeded=True, elapsed_seconds=46)
    assert limiter.snapshot().current_limit == 4

    reservation = limiter.acquire(estimated_tokens=1)
    limiter.release(reservation=reservation, succeeded=True, elapsed_seconds=46)
    assert limiter.snapshot().current_limit == 2

    for _ in range(3):
        reservation = limiter.acquire(estimated_tokens=1)
        limiter.release(reservation=reservation, succeeded=True, elapsed_seconds=46)
    assert limiter.snapshot().current_limit == 2


def test_limited_client_shares_limiter_across_worker_clients() -> None:
    limiter = AdaptiveRequestLimiter(
        initial_limit=1,
        max_limit=1,
        context_token_budget=100,
    )
    first = _Client()
    second = _Client()
    limited_first = LimitedLLMClient(first, limiter)
    limited_second = LimitedLLMClient(second, limiter)

    limited_first.generate("prompt", max_tokens=1)
    limited_second.generate("prompt", max_tokens=1)

    assert first.calls == 1
    assert second.calls == 1
    assert limiter.snapshot().active_requests == 0


def test_limited_client_releases_lease_for_base_exception() -> None:
    class FatalClient(LLMClient):
        def generate(self, prompt, **_kwargs) -> LLMResponse:
            raise KeyboardInterrupt("stop")

    limiter = AdaptiveRequestLimiter(
        initial_limit=1,
        max_limit=1,
        context_token_budget=100,
    )
    client = LimitedLLMClient(FatalClient(), limiter)

    with pytest.raises(KeyboardInterrupt, match="stop"):
        client.generate("prompt", max_tokens=1)

    assert limiter.snapshot().active_requests == 0


def test_limited_client_releases_lease_when_status_publication_interrupts() -> None:
    limiter = AdaptiveRequestLimiter(
        initial_limit=2,
        max_limit=2,
        context_token_budget=100,
    )
    client = LimitedLLMClient(
        _Client(),
        limiter,
        on_snapshot=lambda _snapshot: (_ for _ in ()).throw(KeyboardInterrupt()),
    )

    with pytest.raises(KeyboardInterrupt):
        client.generate("prompt", max_tokens=1)

    snapshot = limiter.snapshot()
    assert snapshot.active_requests == 0
    assert snapshot.current_limit == 2
