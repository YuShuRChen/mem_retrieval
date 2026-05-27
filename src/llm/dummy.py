import json
from typing import Dict, List, Union

from datetime import datetime

from .base import LLMClient, LLMResponse


class DummyLLMClient(LLMClient):
    def generate(self, prompt: Union[str, List[Dict[str, str]]], **kwargs) -> LLMResponse:
        full_prompt = str(prompt)

        if "5W" in full_prompt:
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
        return LLMResponse(prompt=full_prompt, text=text, date=datetime.now().isoformat())
