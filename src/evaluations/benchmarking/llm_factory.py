import os
from typing import Any, Optional
from src.llm.base import LLMClient
from src.llm.dummy import DummyLLMClient

SUPPORTED_PROVIDERS = ("gemini", "openai", "vllm", "lmstudio", "mock")

def get_llm(
    provider: str,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    json_mode: bool = True,
) -> LLMClient:
    """Canonical factory to create the appropriate LLM client."""
    provider_norm = provider.lower()
    
    if provider_norm == "mock" or provider_norm == "dummy":
        return DummyLLMClient()
        
    elif provider_norm == "gemini":
        from src.llm.gemini import Gemini
        key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise ValueError("GEMINI_API_KEY missing. Provide via --api-key or environment.")
        model_name = model or "gemini-3.5-flash"
        return Gemini(api_key=key, model_name=model_name)
        
    elif provider_norm in ["openai", "vllm", "lmstudio"]:
        from src.llm.openai import OpenAILikeClient
        # Default keys for local providers if not specified
        default_key = "EMPTY" if provider_norm in ["vllm", "lmstudio"] else None
        key = api_key or os.environ.get("OPENAI_API_KEY") or default_key
        
        if not key and provider_norm == "openai":
            raise ValueError("OPENAI_API_KEY missing. Provide via --api-key or environment.")
            
        # Determine defaults
        if provider_norm == "lmstudio":
            resolved_url = base_url or "http://localhost:1234/v1"
            model_name = model or "qwen2.5-coder-7b-instruct"
        elif provider_norm == "vllm":
            resolved_url = base_url
            model_name = model
        else:
            resolved_url = base_url or "https://ellm.nrp-nautilus.io/v1"
            model_name = model or "gpt-4o-mini"
            
        return OpenAILikeClient(
            model=model_name,
            base_url=resolved_url,
            api_key=key or "EMPTY",
            json_mode=json_mode,
            timeout=120.0
        )
    else:
        raise ValueError(f"Unknown LLM provider: {provider}")
