from datetime import datetime
from typing import Dict, List, Optional, Union

from openai import (OpenAI, APIStatusError, APITimeoutError, APIConnectionError,
                    RateLimitError, InternalServerError)
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from .base import LLMClient, LLMResponse, format_prompt


class OpenAILikeClient(LLMClient):
    def __init__(self, model: str, base_url: str = "https://ellm.nrp-nautilus.io/v1",
                 api_key: str = "EMPTY", json_mode: bool = True,
                 enable_thinking: Optional[bool] = False,
                 timeout: float = 60.0):
        # Defaults to the NRP (Nautilus) OpenAI-compatible endpoint.
        # For local vLLM/LMStudio pass base_url=http://localhost:xxxx/v1
        #
        # enable_thinking controls qwen3-style reasoning via chat_template_kwargs:
        #   False -> disable reasoning (fast/cheap, best for extraction; works for
        #            qwen3-small, gpt-oss, gemma)
        #   True  -> force reasoning on
        #   None  -> don't send the flag (use for qwen3-big, which 500s on it and
        #            always reasons — give it a large max_tokens instead)
        # timeout: cap each request so a half-dead NRP replica can't hang a worker
        # forever (SDK default is 600s). max_retries=0 -> let tenacity own retries.
        self._client = OpenAI(base_url=base_url, api_key=api_key,
                              timeout=timeout, max_retries=0)
        self.model = model
        self.json_mode = json_mode
        self.enable_thinking = enable_thinking

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10),
           retry=retry_if_exception_type((APITimeoutError, APIConnectionError, RateLimitError, InternalServerError)))
    def generate(self, prompt: Union[str, List[Dict[str, str]]],
                 max_tokens: int = 2048, temperature: float = 0.0, **kwargs) -> LLMResponse:
        # Simple string prompt to OpenAI message format
        messages = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt

        if self.json_mode and "response_format" not in kwargs:
            kwargs["response_format"] = {"type": "json_object"}

        if self.enable_thinking is not None and "extra_body" not in kwargs:
            kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": self.enable_thinking}}

        try:
            resp = self._client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                **kwargs
            )
        except APIStatusError as e:
            # The default str(e) hides the response body (e.g. Cloudflare WAF
            # blocks return 403 with a useful body). Surface it for diagnosis.
            body = getattr(e, "body", None)
            text = getattr(getattr(e, "response", None), "text", "")
            raise APIStatusError(
                f"{e.status_code} body={body or text[:500]!r}",
                response=e.response, body=e.body,
            ) from e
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
