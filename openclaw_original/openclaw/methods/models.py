from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class RetrievalHit:
    path: str
    score: float
    content: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    matched_tags: List[str] = field(default_factory=list)
    expansion: List[str] = field(default_factory=list)
    extra_tags: List[str] = field(default_factory=list)
    comment: str = ""
    topic_id: str = ""
    suggestion: Optional[str] = None
