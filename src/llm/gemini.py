"""Google Gemini Developer API client.

The ingestion pipeline owns provider retries, so this adapter deliberately
disables the SDK's hidden retry loop. That keeps every provider attempt
visible in the ingestion retry and progress accounting.
"""

from datetime import datetime
from typing import Dict, List, Optional, Union

from google import genai
from google.genai import types

from .base import LLMClient, LLMResponse, format_prompt


class Gemini(LLMClient):
    def __init__(
        self,
        api_key: str,
        model_name: str = "gemini-3.5-flash",
        *,
        json_mode: bool = True,
        thinking_level: Optional[str] = None,
        timeout: float = 145.0,
    ):
        self._model_name = model_name
        self.json_mode = json_mode
        self.thinking_level = thinking_level
        self.timeout = float(timeout)
        self._client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=int(self.timeout * 1000),
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )

    @property
    def model_name(self) -> str:
        return self._model_name

    def generate(
        self,
        prompt: Union[str, List[Dict[str, str]]],
        max_tokens: int = 2048,
        temperature: float = 0.0,
        **kwargs,
    ) -> LLMResponse:
        full_prompt = format_prompt(prompt)
        config_values = dict(kwargs)
        config_values.setdefault("max_output_tokens", max_tokens)
        config_values.setdefault("temperature", temperature)
        if self.json_mode:
            config_values.setdefault("response_mime_type", "application/json")
        if self.thinking_level is not None:
            config_values.setdefault(
                "thinking_config",
                types.ThinkingConfig(thinking_level=self.thinking_level),
            )

        response = self._client.models.generate_content(
            model=self._model_name,
            contents=full_prompt,
            config=types.GenerateContentConfig(**config_values),
        )
        response_metadata = response.usage_metadata
        prompt_tokens = (
            getattr(response_metadata, "prompt_token_count", None)
            if response_metadata is not None
            else None
        )
        completion_tokens = (
            getattr(response_metadata, "candidates_token_count", None)
            if response_metadata is not None
            else None
        )
        return LLMResponse(
            prompt=full_prompt,
            text=response.text or "",
            date=datetime.now().isoformat(),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            extra_info=response,
        )
