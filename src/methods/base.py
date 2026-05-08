from abc import ABC, abstractmethod
from pathlib import Path
from typing import List

from src.methods.models import RetrievalHit


class Base(ABC):
    def __init__(self, storage_dir: Path):
        self.storge_dir = Path(storage_dir)
        if not self.storge_dir.exists():
            self.storge_dir.mkdir(parents=True, exist_ok=True)

    @abstractmethod
    def remember(self, raw_text: str, metadata: dict = None):
        pass

    @abstractmethod
    def query(self, question: str, k: int = 5) -> List[RetrievalHit]:
        pass
