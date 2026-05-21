from dataclasses import dataclass, field, asdict
from datetime import date
from typing import Optional, Dict, Tuple, List


@dataclass(frozen=True)
class FiveWs:
    who: List[str] = field(default_factory=lambda: ["n/a"])
    what: List[str] = field(default_factory=lambda: ["n/a"])
    when: List[str] = field(default_factory=lambda: ["n/a"])
    where: List[str] = field(default_factory=lambda: ["n/a"])
    why: List[str] = field(default_factory=lambda: ["n/a"])

    def to_key(self) -> tuple:
        return tuple(self.who), tuple(self.what), tuple(self.when), tuple(self.where), tuple(self.why)

    def to_topic_key(self) -> tuple:
        return tuple(self.who), tuple(self.what), tuple(self.where), tuple(self.why)

    def to_dict(self) -> Dict[str, List[str]]:
        return asdict(self)


@dataclass(frozen=True)
class Note:
    path: str
    date: Optional[date]
    content: str
    tags: List[str]
    five_ws: FiveWs = field(default_factory=FiveWs)
    extra_tags: List[str] = field(default_factory=list)
