from datetime import datetime
from typing import Dict, List, Union

from openai import OpenAI, APITimeoutError, APIConnectionError, RateLimitError, InternalServerError
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from .base import LLMClient, LLMResponse, format_prompt


class OpenAILikeClient(LLMClient):
    def __init__(self, model: str, base_url: str = "https://llm.nrp-nautilus.io/v1",
                 api_key: str = "EMPTY", json_mode: bool = True):
        # Defaults to the NRP (Nautilus) OpenAI-compatible endpoint.
        # For local vLLM/LMStudio pass base_url=http://localhost:xxxx/v1
        self._client = OpenAI(base_url=base_url, api_key=api_key)
        self.model = model
        self.json_mode = json_mode

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10),
           retry=retry_if_exception_type((APITimeoutError, APIConnectionError, RateLimitError, InternalServerError)))
    def generate(self, prompt: Union[str, List[Dict[str, str]]],
                 max_tokens: int = 2048, temperature: float = 0.0, **kwargs) -> LLMResponse:
        # Simple string prompt to OpenAI message format
        messages = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt

        if self.json_mode and "response_format" not in kwargs:
            kwargs["response_format"] = {"type": "json_object"}

        resp = self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            **kwargs
        )
        usage = resp.usage
        prompt_tokens = completion_tokens = None
        if usage:
            prompt_tokens = getattr(usage, "prompt_token_count", None) or getattr(usage, "prompt_tokens", None)
            completion_tokens = getattr(usage, "completion_token_count", None) or getattr(usage, "completion_tokens", None)

        return LLMResponse(
            prompt=format_prompt(prompt),
            text=resp.choices[0].message.content or "",
            date=datetime.now().isoformat(),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            extra_info=resp,
        )
