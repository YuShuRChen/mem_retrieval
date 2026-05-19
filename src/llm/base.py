from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Union


@dataclass
class LLMResponse:
    prompt: str
    text: str
    date: str = None
    extra_info: Any = None


class LLMClient(ABC):
    @abstractmethod
    def generate(self, model, messages: Union[str, List[Dict[str, str]]], config: Dict[str, Any]) -> LLMResponse:
        pass
