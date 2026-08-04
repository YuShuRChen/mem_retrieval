from datetime import datetime
from typing import Dict, List, Optional, Union

from openai import OpenAI, APIStatusError

from .base import LLMClient, LLMResponse, format_prompt


class OpenAILikeClient(LLMClient):
    def __init__(self, model: str, base_url: str = "https://ellm.nrp-nautilus.io/v1",
                 api_key: str = "EMPTY", json_mode: bool = True,
                 enable_thinking: Optional[bool] = False,
                 timeout: float = 145.0,
                 reasoning_effort: Optional[str] = None):
        # Defaults to the NRP (Nautilus) OpenAI-compatible endpoint.
        # For local vLLM/LMStudio pass base_url=http://localhost:xxxx/v1
        #
        # enable_thinking controls qwen3-style reasoning via chat_template_kwargs:
        #   False -> disable reasoning (fast/cheap, best for extraction; works for
        #            qwen3-small and gemma)
        #   True  -> force reasoning on
        #   None  -> don't send the flag (use for qwen3-big, which 500s on it and
        #            always reasons — give it a large max_tokens instead)
        # It does not reach gpt-oss: NRP serves that as gpt-oss-120b, and a
        # 2026-08-03 comparison on the same prompt produced 265 characters of
        # reasoning with enable_thinking=False versus 278 with nothing sent.
        #
        # reasoning_effort ("low"/"medium"/"high") is what gpt-oss-120b honours.
        # The same comparison cut its reasoning to 40 characters and its latency
        # roughly in half at "low". Left as None the field is not sent, so other
        # models keep their existing behaviour.
        # timeout: cap each request so a half-dead NRP replica can't hang a worker
        # forever (SDK default is 600s). max_retries=0 -> retries are managed by the
        # outer retry module.
        self._client = OpenAI(base_url=base_url, api_key=api_key,
                              timeout=timeout, max_retries=0)
        self.model = model
        self.json_mode = json_mode
        self.enable_thinking = enable_thinking
        self.reasoning_effort = reasoning_effort

    def generate(self, prompt: Union[str, List[Dict[str, str]]],
                 max_tokens: int = 2048, temperature: float = 0.0, **kwargs) -> LLMResponse:
        # Simple string prompt to OpenAI message format
        messages = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt

        if self.json_mode and "response_format" not in kwargs:
            kwargs["response_format"] = {"type": "json_object"}

        # Merged rather than assigned: enable_thinking and reasoning_effort are
        # separate knobs for different model families and both may be in play.
        # An explicit extra_body from the caller wins over either.
        extra_body = dict(kwargs.get("extra_body") or {})
        if self.enable_thinking is not None:
            extra_body.setdefault(
                "chat_template_kwargs",
                {"enable_thinking": self.enable_thinking},
            )
        if self.reasoning_effort:
            extra_body.setdefault("reasoning_effort", self.reasoning_effort)
        if extra_body:
            kwargs["extra_body"] = extra_body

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
