from __future__ import annotations

import threading
import time
from datetime import datetime

import pytest
from google.api_core.exceptions import (
    BadGateway,
    DeadlineExceeded,
    ServiceUnavailable,
    TooManyRequests,
)

from src.ingestion.request_limiter import (
    AdaptiveRequestLimiter,
    CHAT_FRAMING_TOKEN_ALLOWANCE,
    LimitedLLMClient,
    RequestOutcome,
    classify_request_outcome,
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


def test_estimate_can_use_a_conservative_prompt_bytes_calibration() -> None:
    assert estimate_request_tokens(
        "abcdefgh",
        10,
        prompt_bytes_per_token=2.0,
    ) == 4 + 10 + CHAT_FRAMING_TOKEN_ALLOWANCE
    with pytest.raises(ValueError, match="at least one"):
        estimate_request_tokens("prompt", 10, prompt_bytes_per_token=0.5)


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

    limiter.release(
        reservation=first,
        outcome=RequestOutcome.SUCCESS,
        elapsed_seconds=1,
    )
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
        limiter.release(
            reservation=reservation,
            outcome=RequestOutcome.SUCCESS,
            elapsed_seconds=1,
        )
    assert limiter.snapshot().current_limit == 2

    reservation = limiter.acquire(estimated_tokens=1)
    limiter.release(
        reservation=reservation,
        outcome=RequestOutcome.OVERLOAD,
        elapsed_seconds=1,
    )
    assert limiter.snapshot().current_limit == 1


def test_slow_successes_do_not_reduce_the_request_limit() -> None:
    limiter = AdaptiveRequestLimiter(
        initial_limit=4,
        max_limit=5,
        context_token_budget=100,
        increase_after_successes=2,
        decrease_cooldown_seconds=60,
    )

    for _ in range(4):
        reservation = limiter.acquire(estimated_tokens=1)
        limiter.release(
            reservation=reservation,
            outcome=RequestOutcome.SUCCESS,
            elapsed_seconds=1_000,
        )
    snapshot = limiter.snapshot()
    assert snapshot.current_limit == 5
    assert snapshot.limit_decreases == 0
    assert snapshot.successful_requests == 4


def test_transport_failure_decreases_by_one_and_overload_halves() -> None:
    limiter = AdaptiveRequestLimiter(
        initial_limit=8,
        max_limit=8,
        context_token_budget=100,
        decrease_cooldown_seconds=0.001,
    )

    reservation = limiter.acquire(estimated_tokens=1)
    limiter.release(
        reservation=reservation,
        outcome=RequestOutcome.TRANSPORT_FAILURE,
        elapsed_seconds=1,
    )
    assert limiter.snapshot().current_limit == 7

    time.sleep(0.002)
    reservation = limiter.acquire(estimated_tokens=1)
    limiter.release(
        reservation=reservation,
        outcome=RequestOutcome.OVERLOAD,
        elapsed_seconds=1,
    )
    snapshot = limiter.snapshot()
    assert snapshot.current_limit == 3
    assert snapshot.transport_failure_events == 1
    assert snapshot.overload_events == 1


def test_noop_decrease_at_minimum_does_not_consume_cooldown() -> None:
    limiter = AdaptiveRequestLimiter(
        initial_limit=1,
        max_limit=2,
        context_token_budget=100,
        increase_after_successes=1,
        decrease_cooldown_seconds=60,
    )

    reservation = limiter.acquire(estimated_tokens=1)
    assert limiter.release(
        reservation=reservation,
        outcome=RequestOutcome.OVERLOAD,
        elapsed_seconds=1,
    ) is None
    assert limiter.snapshot().limit_decreases == 0

    reservation = limiter.acquire(estimated_tokens=1)
    limiter.release(
        reservation=reservation,
        outcome=RequestOutcome.SUCCESS,
        elapsed_seconds=1,
    )
    assert limiter.snapshot().current_limit == 2

    reservation = limiter.acquire(estimated_tokens=1)
    assert limiter.release(
        reservation=reservation,
        outcome=RequestOutcome.OVERLOAD,
        elapsed_seconds=1,
    ) == "decrease_overload"
    snapshot = limiter.snapshot()
    assert snapshot.current_limit == 1
    assert snapshot.limit_decreases == 1


def test_capacity_failure_resets_success_streak_at_minimum_limit() -> None:
    limiter = AdaptiveRequestLimiter(
        initial_limit=1,
        max_limit=2,
        context_token_budget=100,
        increase_after_successes=8,
        decrease_cooldown_seconds=60,
    )

    for _ in range(7):
        reservation = limiter.acquire(estimated_tokens=1)
        limiter.release(
            reservation=reservation,
            outcome=RequestOutcome.SUCCESS,
            elapsed_seconds=1,
        )

    reservation = limiter.acquire(estimated_tokens=1)
    limiter.release(
        reservation=reservation,
        outcome=RequestOutcome.OVERLOAD,
        elapsed_seconds=1,
    )

    reservation = limiter.acquire(estimated_tokens=1)
    assert limiter.release(
        reservation=reservation,
        outcome=RequestOutcome.SUCCESS,
        elapsed_seconds=1,
    ) is None
    assert limiter.snapshot().current_limit == 1


def test_neutral_failure_does_not_adjust_the_request_limit() -> None:
    limiter = AdaptiveRequestLimiter(
        initial_limit=4,
        max_limit=4,
        context_token_budget=100,
    )

    reservation = limiter.acquire(estimated_tokens=1)
    limiter.release(
        reservation=reservation,
        outcome=RequestOutcome.NEUTRAL_FAILURE,
        elapsed_seconds=1,
    )
    assert limiter.snapshot().current_limit == 4


def test_outcome_classifier_distinguishes_capacity_and_transport_errors() -> None:
    class ProviderError(RuntimeError):
        def __init__(self, status_code: int, text: str = "") -> None:
            super().__init__(text)
            self.status_code = status_code

    assert classify_request_outcome(None) is RequestOutcome.SUCCESS
    assert (
        classify_request_outcome(ProviderError(429))
        is RequestOutcome.OVERLOAD
    )
    assert (
        classify_request_outcome(TimeoutError("request timed out"))
        is RequestOutcome.TRANSPORT_FAILURE
    )
    assert (
        classify_request_outcome(DeadlineExceeded("deadline exceeded"))
        is RequestOutcome.TRANSPORT_FAILURE
    )
    assert (
        classify_request_outcome(ServiceUnavailable("service unavailable"))
        is RequestOutcome.OVERLOAD
    )
    assert (
        classify_request_outcome(TooManyRequests("too many requests"))
        is RequestOutcome.OVERLOAD
    )
    assert (
        classify_request_outcome(BadGateway("bad gateway"))
        is RequestOutcome.OVERLOAD
    )
    assert (
        classify_request_outcome(ValueError("bad request"))
        is RequestOutcome.NEUTRAL_FAILURE
    )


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


def test_limited_client_exposes_queue_and_provider_timings() -> None:
    class TimedClient(LLMClient):
        def generate(self, prompt, **_kwargs) -> LLMResponse:
            time.sleep(0.005)
            return LLMResponse(prompt=prompt, text="{}", date="now")

    limiter = AdaptiveRequestLimiter(
        initial_limit=1,
        max_limit=1,
        context_token_budget=100,
    )
    response = LimitedLLMClient(TimedClient(), limiter).generate(
        "prompt", max_tokens=7
    )

    assert response.queue_wait_seconds is not None
    assert response.provider_elapsed_seconds is not None
    assert response.provider_elapsed_seconds >= 0.005
    assert response.limiter_reservation_tokens == (
        len("prompt".encode("utf-8")) + CHAT_FRAMING_TOKEN_ALLOWANCE + 7
    )


def test_limited_client_calibration_does_not_change_provider_request() -> None:
    class RecordingClient(LLMClient):
        def __init__(self) -> None:
            self.request = None

        def generate(self, prompt, **kwargs) -> LLMResponse:
            self.request = (prompt, kwargs)
            return LLMResponse(prompt=prompt, text="{}", date="now")

    provider = RecordingClient()
    limiter = AdaptiveRequestLimiter(
        initial_limit=1,
        max_limit=1,
        context_token_budget=100,
    )
    prompt = [{"role": "user", "content": "abcdefgh"}]
    response = LimitedLLMClient(
        provider,
        limiter,
        prompt_bytes_per_token=2.0,
    ).generate(prompt, max_tokens=7, temperature=0.3)

    assert provider.request == (
        prompt,
        {"max_tokens": 7, "temperature": 0.3},
    )
    assert response.limiter_reservation_tokens == estimate_request_tokens(
        prompt,
        7,
        prompt_bytes_per_token=2.0,
    )


def test_limited_client_attaches_timings_to_provider_failures() -> None:
    class FailingClient(LLMClient):
        def generate(self, _prompt, **_kwargs) -> LLMResponse:
            raise TimeoutError("request timed out")

    limiter = AdaptiveRequestLimiter(
        initial_limit=2,
        max_limit=2,
        context_token_budget=100,
    )
    with pytest.raises(TimeoutError) as raised:
        LimitedLLMClient(FailingClient(), limiter).generate(
            "prompt", max_tokens=7
        )

    error = raised.value
    assert getattr(error, "queue_wait_seconds") is not None
    assert getattr(error, "provider_elapsed_seconds") is not None
    assert getattr(error, "limiter_reservation_tokens") == (
        len("prompt".encode("utf-8")) + CHAT_FRAMING_TOKEN_ALLOWANCE + 7
    )
    assert getattr(error, "limiter_adjustment") == "decrease_transport_failure"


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
