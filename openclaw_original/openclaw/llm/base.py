from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple


@dataclass
class LLMResponse:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    prompt: Optional[str] = None


class LLMClient(ABC):
    @abstractmethod
    def generate(self, prompt: str, max_tokens: int = 512, temperature: float = 0.0) -> LLMResponse:
        pass

    @abstractmethod
    def generate_json(self, prompt: str, max_tokens: int = 512) -> Dict[str, Any]:
        resp = self.generate(prompt, max_tokens=max_tokens, temperature=0.0)
        match = re.search(r"\{.*\}", resp.text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass

        return {}
