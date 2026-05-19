from dataclasses import dataclass, field, asdict
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Tuple

NA = "n/a"


@dataclass
class FiveWs:
    who: List[str] = field(default_factory=lambda: [NA])
    what: List[str] = field(default_factory=lambda: [NA])
    when: List[str] = field(default_factory=lambda: [NA])
    where: List[str] = field(default_factory=lambda: [NA])
    why: List[str] = field(default_factory=lambda: [NA])

    def to_key(self) -> Tuple:
        return tuple(self.who), tuple(self.what), tuple(self.when), tuple(self.where), tuple(self.why)

    def to_dict(self) -> Dict[str, List[str]]:
        return asdict(self)

    def from_dict(self, d: Dict[str, List[str]]):
        self.__dict__.update(d)


@dataclass
class Note:
    path: Path
    date: date
    content: str
    tags: List[Tuple[str, str]]
    five_ws: FiveWs = field(default_factory=FiveWs)
    extra_tags: List[str] = field(default_factory=list)


# from dataclasses import dataclass, field
@dataclass(frozen=True)
class RetrievalHit:
    path: str
    score: float
    content: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
