from typing import Any, Dict, List, Union
from src.llm.base import LLMClient, LLMResponse

class ScriptedLLMClient(LLMClient):
    def __init__(self, responses: List[Any]):
        self.responses = list(responses)
        self.calls = []
        self.call_count = 0

    def generate(self, prompt: Union[str, List[Dict[str, str]]], **kwargs) -> LLMResponse:
        self.calls.append({
            "prompt": prompt,
            "kwargs": kwargs
        })
        if self.call_count >= len(self.responses):
            raise RuntimeError("ScriptedLLMClient called beyond programmed responses")
        
        resp = self.responses[self.call_count]
        self.call_count += 1

        if isinstance(resp, Exception):
            raise resp

        if isinstance(resp, str):
            return LLMResponse(
                prompt=prompt,
                text=resp,
                date="2026-07-21",
                prompt_tokens=10,
                completion_tokens=10
            )
        elif isinstance(resp, dict):
            return LLMResponse(
                prompt=prompt,
                text=resp.get("text", ""),
                date="2026-07-21",
                prompt_tokens=resp.get("prompt_tokens"),
                completion_tokens=resp.get("completion_tokens"),
                extra_info=resp.get("extra_info")
            )
        elif isinstance(resp, LLMResponse):
            return resp
        else:
            raise TypeError(f"Invalid scripted response type: {type(resp)}")
