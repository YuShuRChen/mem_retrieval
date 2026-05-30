from dataclasses import dataclass, field, asdict
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Tuple

NA = "n/a"


@dataclass(frozen=True)
class FiveWs:
    who: List[str]
    what: List[str]
    when: List[str]
    where: List[str]
    why: List[str]

    def to_key(self) -> Tuple:
        return tuple(self.who), tuple(self.what), tuple(self.when), tuple(self.where), tuple(self.why)

    def to_dict(self) -> Dict[str, List[str]]:
        return asdict(self)


@dataclass(frozen=True)
class Note:
    path: Path
    date: date
    turn: int
    content: str
    tags: List[Tuple[str, str]]
    five_ws: FiveWs
    extra_tags: List[str]


# from dataclasses import dataclass, field
@dataclass(frozen=True)
class RetrievalHit:
    path: str
    score: float
    content: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
