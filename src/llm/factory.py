"""Construct configured LLM clients for ingestion and evaluation workflows."""

import os
import math
from typing import Optional

from src.llm.base import LLMClient
from src.llm.dummy import DummyLLMClient

SUPPORTED_PROVIDERS = (
    "gemini", "openai", "nautilus", "vllm", "lmstudio", "mock"
)
DEFAULT_OPENAI_REQUEST_TIMEOUT_SECONDS = 145.0

def get_default_model(provider: str) -> Optional[str]:
    """Get the default model name for a provider."""
    provider_norm = provider.lower()
    if provider_norm == "mock" or provider_norm == "dummy":
        return "dummy"
    elif provider_norm == "gemini":
        return "gemini-3.5-flash"
    elif provider_norm == "openai":
        return "gpt-4o-mini"
    elif provider_norm == "lmstudio":
        return "qwen2.5-coder-7b-instruct"
    return None


def get_llm(
    provider: str,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    json_mode: bool = True,
    request_timeout_seconds: float = (
        DEFAULT_OPENAI_REQUEST_TIMEOUT_SECONDS
    ),
) -> LLMClient:
    """Canonical factory to create the appropriate LLM client."""
    provider_norm = provider.lower()
    if (
        not isinstance(request_timeout_seconds, (int, float))
        or isinstance(request_timeout_seconds, bool)
        or not math.isfinite(float(request_timeout_seconds))
        or request_timeout_seconds <= 0
    ):
        raise ValueError(
            "request_timeout_seconds must be a positive finite number."
        )
    
    if provider_norm == "mock" or provider_norm == "dummy":
        return DummyLLMClient()
        
    resolved_model = model or get_default_model(provider)
    if not resolved_model and provider_norm in {"vllm", "nautilus"}:
        raise ValueError(
            f"Provider '{provider_norm}' requires an explicit model name. "
            "Please supply --model."
        )

    if provider_norm == "gemini":
        from src.llm.gemini import Gemini
        key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise ValueError("GEMINI_API_KEY missing. Provide via --api-key or environment.")
        return Gemini(
            api_key=key,
            model_name=resolved_model,
            json_mode=json_mode,
            thinking_level=None,
            timeout=float(request_timeout_seconds),
        )
        
    elif provider_norm in ["openai", "nautilus", "vllm", "lmstudio"]:
        from src.llm.openai import OpenAILikeClient
        # Default keys for local providers if not specified
        default_key = "EMPTY" if provider_norm in ["vllm", "lmstudio"] else None
        env_key_name = (
            "NAUTILUS_API_KEY" if provider_norm == "nautilus"
            else "OPENAI_API_KEY"
        )
        key = api_key or os.environ.get(env_key_name) or default_key
        
        if not key and provider_norm in {"openai", "nautilus"}:
            raise ValueError(
                f"{env_key_name} missing. Provide via --api-key or environment."
            )
            
        # Determine defaults
        if provider_norm == "lmstudio":
            resolved_url = base_url or "http://localhost:1234/v1"
        elif provider_norm == "vllm":
            resolved_url = base_url
        elif provider_norm == "nautilus":
            resolved_url = (
                base_url
                or os.environ.get("NAUTILUS_BASE_URL")
                or "https://ellm.nrp-nautilus.io/v1"
            )
        else:
            resolved_url = (
                base_url
                or os.environ.get("OPENAI_BASE_URL")
                or "https://api.openai.com/v1"
            )
            
        return OpenAILikeClient(
            model=resolved_model,
            base_url=resolved_url,
            api_key=key or "EMPTY",
            json_mode=json_mode,
            timeout=float(request_timeout_seconds),
        )
    else:
        raise ValueError(f"Unknown LLM provider: {provider}")
