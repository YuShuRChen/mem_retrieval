import unittest
import sys

class TestLLMErrors(unittest.TestCase):
    def test_error_inheritance(self):
        from src.llm.errors import LLMError, LLMResponseError, LLMResponseParseError
        
        # Test class inheritance hierarchy
        self.assertTrue(issubclass(LLMResponseParseError, LLMResponseError))
        self.assertTrue(issubclass(LLMResponseError, LLMError))
        self.assertTrue(issubclass(LLMError, RuntimeError))
        
        # Verify it does not inherit from TagGraph-specific StructuralResponseError
        from src.methods.tag_graph.ingestion.errors import StructuralResponseError
        self.assertFalse(issubclass(LLMError, StructuralResponseError))
        self.assertFalse(issubclass(LLMResponseParseError, StructuralResponseError))

    def test_imports_isolation(self):
        # Clear modules from cache to test import isolation
        orig_modules = sys.modules.copy()
        try:
            keys_to_remove = [k for k in sys.modules if k.startswith("src.methods") or k.startswith("src.evaluations")]
            for k in keys_to_remove:
                sys.modules.pop(k, None)
                
            # Perform import of errors
            from src.llm.errors import LLMError
            
            # Assert that tag_graph or evaluations modules are not loaded
            loaded_modules = list(sys.modules.keys())
            for mod in loaded_modules:
                self.assertFalse(mod.startswith("src.methods.tag_graph"), f"Module {mod} was imported unexpectedly")
                self.assertFalse(mod.startswith("src.evaluations"), f"Module {mod} was imported unexpectedly")
        finally:
            sys.modules.clear()
            sys.modules.update(orig_modules)


class TestOpenAIExceptionHandling(unittest.TestCase):
    def test_official_openai_request_omits_chat_template_kwargs(self):
        from unittest.mock import MagicMock
        from src.llm.openai import OpenAILikeClient

        client = OpenAILikeClient("gpt-4.1-mini")
        client._client = MagicMock()
        client._client.chat.completions.create.return_value = MagicMock(
            usage=None,
            choices=[MagicMock(message=MagicMock(content="answer"))],
        )

        client.generate("hello")

        request = client._client.chat.completions.create.call_args.kwargs
        self.assertNotIn("extra_body", request)

    def test_compatible_endpoint_keeps_chat_template_kwargs(self):
        from unittest.mock import MagicMock
        from src.llm.openai import OpenAILikeClient

        client = OpenAILikeClient(
            "qwen3-small", base_url="https://ellm.nrp-nautilus.io/v1"
        )
        client._client = MagicMock()
        client._client.chat.completions.create.return_value = MagicMock(
            usage=None,
            choices=[MagicMock(message=MagicMock(content="answer"))],
        )

        client.generate("hello")

        request = client._client.chat.completions.create.call_args.kwargs
        self.assertEqual(
            request["extra_body"],
            {"chat_template_kwargs": {"enable_thinking": False}},
        )

    def test_openai_api_status_error_handling(self):
        from unittest.mock import MagicMock
        from openai import APIStatusError
        from src.llm.openai import OpenAILikeClient
        from src.llm.retry import classify_provider_exception

        # Create a mock response
        mock_response = MagicMock()
        mock_response.status_code = 429
        mock_response.text = "Rate limited by upstream"

        # Instantiate APIStatusError
        status_error = APIStatusError(
            message="Rate limit exceeded",
            response=mock_response,
            body={"error": "too many requests"}
        )

        client = OpenAILikeClient("test-model")
        # Mock self._client.chat.completions.create to raise status_error
        client._client = MagicMock()
        client._client.chat.completions.create.side_effect = status_error

        # 1. Verify the client method raises APIStatusError with details surfaced
        with self.assertRaises(APIStatusError) as ctx:
            client.generate("hello")

        # check status code and body are surfaced
        self.assertIn("429", str(ctx.exception))
        self.assertIn("too many requests", str(ctx.exception))

        # 2. Verify that classify_provider_exception correctly classifies it as a transient error
        self.assertEqual(classify_provider_exception(ctx.exception), "transient")

        # 3. Verify normal exceptions (e.g. ValueError) are not wrapped into APIStatusError
        client._client.chat.completions.create.side_effect = ValueError("Some validation error")
        with self.assertRaises(ValueError):
            client.generate("hello")
