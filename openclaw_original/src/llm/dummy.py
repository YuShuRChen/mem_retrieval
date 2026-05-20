import json

from src.llm.base import LLMClient, LLMResponse


class DummyLLMClient(LLMClient):
    def generate(self, prompt: str, max_tokens: int = 512, temperature: float = 0.0) -> LLMResponse:
        text = ""
        # If the harness asked for 5W extraction, return a stub JSON.
        if "5W" in prompt or "JSON" in prompt:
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
        return LLMResponse(text=text, prompt_tokens=len(prompt) // 4, completion_tokens=len(text) // 4)
