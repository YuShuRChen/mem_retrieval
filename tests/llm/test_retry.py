import unittest
from unittest.mock import MagicMock
from tests.methods.tag_graph.ingestion.test_helpers import ScriptedLLMClient
from src.llm.retry import (
    generate_with_provider_retry,
    classify_provider_exception,
    is_empty_body_403,
    provider_status_code,
)
from src.ingestion.errors import is_fatal_ingestion_exception
from src.llm.errors import (
    LLMAuthenticationError,
    LLMTransientError,
    LLMRateLimitError,
    LLMTimeoutError,
    LLMConnectionError,
    LLMResponseParseError,
)
from openai import RateLimitError, APITimeoutError, APIConnectionError
from google.api_core.exceptions import DeadlineExceeded, ResourceExhausted

class TestLLMRetry(unittest.TestCase):
    def setUp(self):
        self.sleep_calls = []

    def fake_sleep(self, seconds):
        self.sleep_calls.append(seconds)

    def test_immediate_success(self):
        client = ScriptedLLMClient(['{"concepts": []}'])
        response = generate_with_provider_retry(
            client,
            prompt="test",
            sleep_fn=self.fake_sleep,
        )
        self.assertEqual(response.text, '{"concepts": []}')
        self.assertEqual(len(self.sleep_calls), 0)
        self.assertEqual(client.call_count, 1)

    def test_transient_failure_then_success(self):
        class Dummy503Error(Exception):
            pass

        client = ScriptedLLMClient([
            Dummy503Error("503 service unavailable"),
            '{"concepts": []}'
        ])
        
        retry_calls = []
        def on_retry(attempt, max_attempts, exc, wait_seconds):
            retry_calls.append((attempt, max_attempts, exc, wait_seconds))

        response = generate_with_provider_retry(
            client,
            prompt="test",
            sleep_fn=self.fake_sleep,
            random_fn=lambda: 0.0,
            on_retry=on_retry,
        )
        self.assertEqual(response.text, '{"concepts": []}')
        self.assertEqual(client.call_count, 2)
        self.assertEqual(len(self.sleep_calls), 1)
        self.assertEqual(self.sleep_calls[0], 2.0) # 2 ** 1
        
        self.assertEqual(len(retry_calls), 1)
        self.assertEqual(retry_calls[0][0], 1)
        self.assertEqual(retry_calls[0][1], 6)
        self.assertTrue(isinstance(retry_calls[0][2], Dummy503Error))

    def test_provider_status_code_supports_google_sdk_style_errors(self):
        class GoogleServerError(Exception):
            code = 500

        class GoogleAuthenticationError(Exception):
            code = 401

        server_error = GoogleServerError("Internal error encountered")
        self.assertEqual(provider_status_code(server_error), 500)
        self.assertEqual(classify_provider_exception(server_error), "transient")
        self.assertEqual(
            classify_provider_exception(GoogleAuthenticationError("bad key")),
            "authentication",
        )

    def test_local_value_error_wins_over_status_shaped_attribute(self):
        error = ValueError("invalid local value")
        error.code = 500
        self.assertEqual(classify_provider_exception(error), "non_retryable")

    def test_attempt_lifecycle_callbacks_cover_every_request(self):
        class Dummy503Error(Exception):
            pass

        client = ScriptedLLMClient([
            Dummy503Error("503 service unavailable"),
            '{"concepts": []}',
        ])
        starts = []
        successes = []
        errors = []

        generate_with_provider_retry(
            client,
            prompt="test",
            max_attempts=3,
            sleep_fn=self.fake_sleep,
            random_fn=lambda: 0.0,
            on_attempt_start=lambda *args: starts.append(args),
            on_attempt_success=lambda *args: successes.append(args),
            on_attempt_error=lambda *args: errors.append(args),
        )

        self.assertEqual(starts, [(1, 3), (2, 3)])
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0][0:2], (1, 3))
        self.assertIsInstance(errors[0][2], Dummy503Error)
        self.assertGreaterEqual(errors[0][3], 0)
        self.assertEqual(errors[0][4], "transient")
        self.assertTrue(errors[0][5])
        self.assertEqual(errors[0][6], 2.0)
        self.assertEqual(len(successes), 1)
        self.assertEqual(successes[0][0:2], (2, 3))
        self.assertGreaterEqual(successes[0][3], 0)

    def test_several_transient_failures(self):
        class RateLimit(Exception):
            pass
        class Timeout(Exception):
            pass
        class ServiceUnavailable(Exception):
            pass

        client = ScriptedLLMClient([
            RateLimit("429 rate limit exceeded"),
            Timeout("timeout occurred"),
            ServiceUnavailable("503 service unavailable"),
            '{"concepts": []}'
        ])

        response = generate_with_provider_retry(
            client,
            prompt="test",
            sleep_fn=self.fake_sleep,
            random_fn=lambda: 1.0, # jitter = 10.0
        )
        self.assertEqual(response.text, '{"concepts": []}')
        self.assertEqual(client.call_count, 4)
        self.assertEqual(len(self.sleep_calls), 3)
        self.assertEqual(self.sleep_calls[0], 2.0 + 10.0) # 2**1 + 10.0
        self.assertEqual(self.sleep_calls[1], 4.0 + 10.0) # 2**2 + 10.0
        self.assertEqual(self.sleep_calls[2], 8.0 + 10.0) # 2**3 + 10.0

    def test_retry_exhaustion(self):
        class DummyTimeout(Exception):
            pass

        client = ScriptedLLMClient([DummyTimeout("timeout")] * 6)

        with self.assertRaises(LLMTimeoutError):
            generate_with_provider_retry(
                client,
                prompt="test",
                max_attempts=5,
                sleep_fn=self.fake_sleep,
                random_fn=lambda: 0.0,
            )
        
        self.assertEqual(client.call_count, 5)
        # Should sleep 4 times (after attempts 1, 2, 3, 4) but NOT after the 5th (final) failure
        self.assertEqual(len(self.sleep_calls), 4)

    def test_final_wrapped_error_preserves_limiter_timing(self):
        class TimedTimeout(Exception):
            pass

        error = TimedTimeout("request timed out")
        error.queue_wait_seconds = 12.5
        error.provider_elapsed_seconds = 120.0
        error.limiter_reservation_tokens = 4112
        error.limiter_adjustment = "decrease_transport_failure"
        client = ScriptedLLMClient([error])

        with self.assertRaises(LLMTimeoutError) as raised:
            generate_with_provider_retry(
                client,
                prompt="test",
                max_attempts=1,
                sleep_fn=self.fake_sleep,
            )

        wrapped = raised.exception
        self.assertEqual(wrapped.queue_wait_seconds, 12.5)
        self.assertEqual(wrapped.provider_elapsed_seconds, 120.0)
        self.assertEqual(wrapped.limiter_reservation_tokens, 4112)
        self.assertEqual(
            wrapped.limiter_adjustment, "decrease_transport_failure"
        )

    def test_authentication_failure(self):
        class AuthError(Exception):
            pass

        client = ScriptedLLMClient([AuthError("401 unauthorized")])

        with self.assertRaises(LLMAuthenticationError):
            generate_with_provider_retry(
                client,
                prompt="test",
                sleep_fn=self.fake_sleep,
            )
        self.assertEqual(client.call_count, 1)
        self.assertEqual(len(self.sleep_calls), 0)

    def test_quota_failure(self):
        class QuotaError(Exception):
            pass

        client = ScriptedLLMClient([QuotaError("insufficient_quota")])

        with self.assertRaises(LLMAuthenticationError):
            generate_with_provider_retry(
                client,
                prompt="test",
                sleep_fn=self.fake_sleep,
            )
        self.assertEqual(client.call_count, 1)

    def test_invalid_api_key(self):
        class Key1(Exception):
            pass
        class Key2(Exception):
            pass

        client = ScriptedLLMClient([Key1("invalid API key")])
        with self.assertRaises(LLMAuthenticationError):
            generate_with_provider_retry(client, prompt="test", sleep_fn=self.fake_sleep)

        client = ScriptedLLMClient([Key2("invalid_api_key")])
        with self.assertRaises(LLMAuthenticationError):
            generate_with_provider_retry(client, prompt="test", sleep_fn=self.fake_sleep)

    def test_local_value_error_no_retry(self):
        class LocalValueError(ValueError):
            pass

        client = ScriptedLLMClient([LocalValueError("invalid concept fields")])

        with self.assertRaises(LocalValueError):
            generate_with_provider_retry(
                client,
                prompt="test",
                sleep_fn=self.fake_sleep,
            )
        self.assertEqual(client.call_count, 1)
        self.assertEqual(len(self.sleep_calls), 0)

    def test_local_error_containing_401(self):
        client = ScriptedLLMClient([ValueError("invalid tag finance/401(k)")])

        with self.assertRaises(ValueError):
            generate_with_provider_retry(
                client,
                prompt="test",
                sleep_fn=self.fake_sleep,
            )
        self.assertEqual(client.call_count, 1)
        self.assertEqual(len(self.sleep_calls), 0)

    def test_local_error_containing_503(self):
        client = ScriptedLLMClient([ValueError("invalid field value 503")])

        with self.assertRaises(ValueError):
            generate_with_provider_retry(
                client,
                prompt="test",
                sleep_fn=self.fake_sleep,
            )
        self.assertEqual(client.call_count, 1)
        self.assertEqual(len(self.sleep_calls), 0)

    def test_max_attempts_validation(self):
        client = ScriptedLLMClient(['{"concepts": []}'])
        with self.assertRaises(ValueError):
            generate_with_provider_retry(client, prompt="test", max_attempts=0)
        with self.assertRaises(ValueError):
            generate_with_provider_retry(client, prompt="test", max_attempts=-5)

    def test_openai_and_gemini_exceptions_classification(self):
        # 1. OpenAI RateLimitError
        mock_response = MagicMock()
        mock_response.status_code = 429
        openai_rate_limit = RateLimitError("rate limit exceeded", response=mock_response, body=None)
        self.assertEqual(classify_provider_exception(openai_rate_limit), "transient")

        # 2. OpenAI APITimeoutError
        openai_timeout = APITimeoutError("request timed out")
        self.assertEqual(classify_provider_exception(openai_timeout), "transient")

        # 3. OpenAI APIConnectionError
        openai_connection = APIConnectionError(request=MagicMock())
        self.assertEqual(classify_provider_exception(openai_connection), "transient")

        # 4. Gemini DeadlineExceeded
        gemini_timeout = DeadlineExceeded("deadline exceeded")
        self.assertEqual(classify_provider_exception(gemini_timeout), "transient")

        # 5. Gemini ResourceExhausted
        gemini_rate_limit = ResourceExhausted("resource exhausted")
        self.assertEqual(classify_provider_exception(gemini_rate_limit), "transient")

        # 6. Unsupported generic exception passes through as non-retryable
        unsupported = RuntimeError("Some unknown internal client exception")
        self.assertEqual(classify_provider_exception(unsupported), "non_retryable")

    def test_empty_body_403_is_transient_but_explicit_403_is_not(self):
        class Response:
            status_code = 403
            text = ""

        class Empty403Error(Exception):
            status_code = 403
            body = None
            response = Response()

        empty = Empty403Error("403 body=''")
        self.assertTrue(is_empty_body_403(empty))
        self.assertEqual(classify_provider_exception(empty), "transient")

        explicit = Empty403Error("403 forbidden")
        explicit.body = {"error": "forbidden"}
        self.assertFalse(is_empty_body_403(explicit))
        self.assertEqual(classify_provider_exception(explicit), "non_retryable")

    def test_exhausted_empty_body_403_remains_nonfatal_transient(self):
        class Response:
            status_code = 403
            text = ""

        class Empty403Error(Exception):
            status_code = 403
            body = None
            response = Response()

        client = ScriptedLLMClient([
            Empty403Error("403 body=''"),
            Empty403Error("403 body=''"),
        ])
        with self.assertRaises(LLMTransientError) as raised:
            generate_with_provider_retry(
                client,
                prompt="test",
                max_attempts=2,
                sleep_fn=self.fake_sleep,
                random_fn=lambda: 0.0,
            )
        self.assertFalse(is_fatal_ingestion_exception(raised.exception))
        self.assertEqual(client.call_count, 2)

    def test_explicit_403_remains_fatal(self):
        self.assertTrue(
            is_fatal_ingestion_exception(RuntimeError("403 forbidden"))
        )
