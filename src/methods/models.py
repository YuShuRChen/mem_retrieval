from dataclasses import dataclass
from typing import Any, Dict


@dataclass(frozen=True)
class RetrievalHit:
    path: str
    content: str
    metadata: Dict[str, Any]
