from dataclasses import dataclass, field
from typing import Any, Dict


@dataclass(frozen=True)
class RetrievalHit:
    path: str
    score: float
    content: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
