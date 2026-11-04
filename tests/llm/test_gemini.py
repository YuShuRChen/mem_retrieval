from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from src.llm.gemini import Gemini


def _response(text: str = '{"concepts": [], "non_memory_tags": []}'):
    return SimpleNamespace(
        text=text,
        usage_metadata=SimpleNamespace(
            prompt_token_count=123,
            candidates_token_count=17,
        ),
    )


def test_request_uses_visible_retries_json_and_explicit_thinking_level():
    with patch("src.llm.gemini.genai.Client") as constructor:
        sdk_client = MagicMock()
        sdk_client.models.generate_content.return_value = _response()
        constructor.return_value = sdk_client

        client = Gemini(
            api_key="secret",
            model_name="model-with-thinking",
            json_mode=True,
            thinking_level="minimal",
            timeout=180,
        )
        response = client.generate("extract this", max_tokens=4096)

    http_options = constructor.call_args.kwargs["http_options"]
    assert http_options.timeout == 180_000
    assert http_options.retry_options.attempts == 1

    request = sdk_client.models.generate_content.call_args.kwargs
    assert request["model"] == "model-with-thinking"
    assert request["contents"] == "extract this"
    config = request["config"]
    assert config.max_output_tokens == 4096
    assert config.temperature == 0.0
    assert config.response_mime_type == "application/json"
    assert config.thinking_config.thinking_level.value == "MINIMAL"
    assert response.text == '{"concepts": [], "non_memory_tags": []}'
    assert response.prompt_tokens == 123
    assert response.completion_tokens == 17


def test_non_json_non_thinking_request_omits_optional_configuration():
    with patch("src.llm.gemini.genai.Client") as constructor:
        sdk_client = MagicMock()
        sdk_client.models.generate_content.return_value = _response("answer")
        constructor.return_value = sdk_client

        client = Gemini(
            api_key="secret",
            model_name="gemini-custom",
            json_mode=False,
            thinking_level=None,
        )
        client.generate("question")

    config = sdk_client.models.generate_content.call_args.kwargs["config"]
    assert config.response_mime_type is None
    assert config.thinking_config is None
