from openai import OpenAI
from typing import Dict, List, Union
from .base import LLMClient, LLMResponse

class OpenAILikeClient(LLMClient):
    def __init__(self, model: str, base_url: str = None, api_key: str = "EMPTY"):
        # base_url for vLLM/LMStudio is usually http://localhost:xxxx/v1
        self._client = OpenAI(base_url=base_url, api_key=api_key)
        self.model = model

    def generate(self, prompt: Union[str, List[Dict[str, str]]], max_tokens: int = 512, temperature: float = 0.0, **kwargs) -> LLMResponse:
        # Simple string prompt to OpenAI message format
        messages = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
        
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            **kwargs
        )
        usage = resp.usage
        return LLMResponse(
            text=resp.choices[0].message.content or "",
            prompt_tokens=usage.prompt_token_count if hasattr(usage, 'prompt_token_count') else usage.prompt_tokens,
            completion_tokens=usage.completion_token_count if hasattr(usage, 'completion_token_count') else usage.completion_tokens,
            prompt=str(prompt)
        )
