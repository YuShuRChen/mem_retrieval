import sys
from types import ModuleType
from unittest.mock import MagicMock, patch

import pytest

from src.llm.dummy import DummyLLMClient
from src.llm.factory import (
    DEFAULT_OPENAI_REQUEST_TIMEOUT_SECONDS,
    SUPPORTED_PROVIDERS,
    get_default_model,
    get_llm,
)


@pytest.fixture
def gemini_constructor(monkeypatch):
    module = ModuleType("src.llm.gemini")
    constructor = MagicMock()
    module.Gemini = constructor
    monkeypatch.setitem(sys.modules, "src.llm.gemini", module)
    return constructor


def test_supported_providers_and_defaults_are_unchanged():
    assert SUPPORTED_PROVIDERS == (
        "gemini",
        "openai",
        "nautilus",
        "vllm",
        "lmstudio",
        "mock",
    )
    assert get_default_model("mock") == "dummy"
    assert get_default_model("dummy") == "dummy"
    assert get_default_model("gemini") == "gemini-3.5-flash"
    assert get_default_model("openai") == "gpt-4o-mini"
    assert get_default_model("nautilus") is None
    assert get_default_model("lmstudio") == "qwen2.5-coder-7b-instruct"
    assert get_default_model("vllm") is None


@pytest.mark.parametrize("provider", ["mock", "dummy", "MOCK"])
def test_dummy_provider_constructs_dummy_client(provider):
    assert isinstance(get_llm(provider), DummyLLMClient)


def test_unknown_provider_is_rejected():
    with pytest.raises(ValueError, match="Unknown LLM provider"):
        get_llm("unknown")


def test_vllm_requires_explicit_model():
    with pytest.raises(ValueError, match="requires an explicit model"):
        get_llm("vllm")


def test_gemini_constructor_receives_explicit_configuration(gemini_constructor):
    sentinel = object()
    gemini_constructor.return_value = sentinel
    result = get_llm(
        "gemini",
        model="gemini-custom",
        api_key="explicit-key",
        base_url="ignored",
        json_mode=False,
    )

    assert result is sentinel
    gemini_constructor.assert_called_once_with(
        api_key="explicit-key",
        model_name="gemini-custom",
        json_mode=False,
        thinking_level=None,
        timeout=DEFAULT_OPENAI_REQUEST_TIMEOUT_SECONDS,
    )


def test_gemini_uses_environment_key(monkeypatch, gemini_constructor):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "google-key")

    get_llm("gemini")

    gemini_constructor.assert_called_once_with(
        api_key="google-key",
        model_name="gemini-3.5-flash",
        json_mode=True,
        thinking_level=None,
        timeout=DEFAULT_OPENAI_REQUEST_TIMEOUT_SECONDS,
    )


def test_gemini_forwards_timeout_without_model_specific_policy(
    gemini_constructor,
):
    get_llm(
        "gemini",
        model="gemini-custom",
        api_key="gemini-key",
        request_timeout_seconds=180,
    )

    gemini_constructor.assert_called_once_with(
        api_key="gemini-key",
        model_name="gemini-custom",
        json_mode=True,
        thinking_level=None,
        timeout=180.0,
    )


def test_gemini_requires_api_key(monkeypatch, gemini_constructor):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    with pytest.raises(ValueError, match="GEMINI_API_KEY missing"):
        get_llm("gemini")


def test_openai_constructor_receives_all_options():
    sentinel = object()
    with patch(
        "src.llm.openai.OpenAILikeClient",
        return_value=sentinel,
    ) as constructor:
        result = get_llm(
            "openai",
            model="gpt-custom",
            api_key="openai-key",
            base_url="https://example.test/v1",
            json_mode=False,
        )

    assert result is sentinel
    constructor.assert_called_once_with(
        model="gpt-custom",
        base_url="https://example.test/v1",
        api_key="openai-key",
        json_mode=False,
        timeout=DEFAULT_OPENAI_REQUEST_TIMEOUT_SECONDS,
    )


def test_openai_requires_api_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with pytest.raises(ValueError, match="OPENAI_API_KEY missing"):
        get_llm("openai")


def test_openai_defaults_to_official_endpoint():
    with patch("src.llm.openai.OpenAILikeClient") as constructor:
        get_llm("openai", api_key="openai-key")

    assert constructor.call_args.kwargs["base_url"] == "https://api.openai.com/v1"


def test_nautilus_uses_separate_key_and_endpoint(monkeypatch):
    monkeypatch.setenv("NAUTILUS_API_KEY", "nautilus-key")
    with patch("src.llm.openai.OpenAILikeClient") as constructor:
        get_llm("nautilus", model="qwen3-small")

    assert constructor.call_args.kwargs["api_key"] == "nautilus-key"
    assert constructor.call_args.kwargs["base_url"] == (
        "https://ellm.nrp-nautilus.io/v1"
    )


def test_nautilus_does_not_fall_back_to_openai_key(monkeypatch):
    monkeypatch.delenv("NAUTILUS_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")

    with pytest.raises(ValueError, match="NAUTILUS_API_KEY missing"):
        get_llm("nautilus", model="qwen3-small")


def test_lmstudio_defaults_are_unchanged(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with patch("src.llm.openai.OpenAILikeClient") as constructor:
        get_llm("lmstudio", json_mode=False)

    constructor.assert_called_once_with(
        model="qwen2.5-coder-7b-instruct",
        base_url="http://localhost:1234/v1",
        api_key="EMPTY",
        json_mode=False,
        timeout=DEFAULT_OPENAI_REQUEST_TIMEOUT_SECONDS,
    )


def test_vllm_forwards_model_and_base_url(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with patch("src.llm.openai.OpenAILikeClient") as constructor:
        get_llm(
            "vllm",
            model="served-model",
            base_url="http://vllm.test/v1",
        )

    constructor.assert_called_once_with(
        model="served-model",
        base_url="http://vllm.test/v1",
        api_key="EMPTY",
        json_mode=True,
        timeout=DEFAULT_OPENAI_REQUEST_TIMEOUT_SECONDS,
    )


def test_openai_forwards_custom_request_timeout():
    with patch("src.llm.openai.OpenAILikeClient") as constructor:
        get_llm(
            "openai",
            api_key="openai-key",
            request_timeout_seconds=240,
        )

    assert constructor.call_args.kwargs["timeout"] == 240.0


@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan")])
def test_request_timeout_must_be_positive_and_finite(timeout):
    with pytest.raises(ValueError, match="positive finite"):
        get_llm(
            "openai",
            api_key="openai-key",
            request_timeout_seconds=timeout,
        )
