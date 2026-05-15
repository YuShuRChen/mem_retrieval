import json
from typing import Any, Dict

from src.llm.base import LLMClient, LLMResponse


class DummyLLMClient(LLMClient):
    def generate(self, model, messages: str, config: Dict[str, Any]) -> LLMResponse:
        if "5W" in messages:
            text = json.dumps({
                "who": ["#who/me"],
                "what": ["#what/Test"],
                "when": ["2026-05-11"],
                "where": ["n/a"],
                "why": ["n/a"],
                "summary": "A dummy memory",
            })
        else:
            text = "A dummy response"
        return LLMResponse(prompt=messages, text=text, date="2026-05-11")
