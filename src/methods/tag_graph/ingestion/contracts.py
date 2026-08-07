from dataclasses import dataclass, field
from typing import Any, List, Dict


@dataclass(frozen=True)
class TurnInput:
    user_text: str
    assistant_text: str
    history_context: str


@dataclass(frozen=True)
class StageStatus:
    user_concepts: str
    assistant_concepts: str
    mapping: str
    pruning: str


@dataclass(frozen=True)
class TurnIngestionResult:
    user_concepts: List[dict]
    assistant_concepts: List[dict]
    candidates: List[dict]
    mappings: List[dict]
    proposed_mappings: List[dict]
    tags: Dict[str, List[str]]
    stage_status: StageStatus
    metrics: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    aliases: Dict[str, List[str]] = field(default_factory=dict)
    has_memory_worthy_content: bool = True
