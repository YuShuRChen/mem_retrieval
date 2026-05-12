from dataclasses import dataclass, field
from datetime import date
from typing import Optional, Dict, Tuple, List


@dataclass(frozen=True)
class FiveWs:
    when: List[str]
    who: List[str] = "n/a"
    what: List[str] = "n/a"
    where: List[str] = "n/a"
    why: List[str] = "n/a"

    def to_key(self) -> tuple:
        return self.who, self.what, self.when, self.where, self.why

    def to_topic_key(self) -> tuple:
        """The 4-W identity key for persistent subject clustering."""
        return self.who, self.what, self.where, self.why


@dataclass(frozen=True)
class Note:
    path: str
    date: Optional[date]
    content: str
    tags: List[str]
    five_ws: FiveWs = field(default_factory=FiveWs)
    extra_tags: List[str] = field(default_factory=list)
#
#
# @dataclass(frozen=True)
# class RetrievalHit:
#     path: str
#     score: float
#     matched_tags: List[str] = field(default_factory=list)
#     expansion: List[str] = field(default_factory=list)
#     extra_tags: List[str] = field(default_factory=list)
#     comment: str = ""
#     topic_id: Optional[str] = None
#     suggestion: Optional[str] = None
