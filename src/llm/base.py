from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Union


@dataclass
class LLMResponse:
    prompt: Union[str, List[Dict[str, str]]]
    text: str
    date: str
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    extra_info: Any = None


class LLMClient(ABC):
    @abstractmethod
    def generate(self, prompt: Union[str, List[Dict[str, str]]], **kwargs) -> LLMResponse:
        pass


def format_prompt(prompt: Union[str, List[Dict[str, str]]]) -> str:
    if isinstance(prompt, str):
        return prompt
    return "\n\n".join(f"### {msg.get('role', 'user').upper()}\n{msg.get('content', '')}" for msg in prompt)
