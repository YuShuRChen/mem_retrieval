from abc import ABC, abstractmethod
from pathlib import Path
from typing import List

from src.llm.base import LLMClient
from src.methods.models import RetrievalHit


class Base(ABC):
    def __init__(self, storage_dir: Path, llm: LLMClient):
        self.storage_dir = Path(storage_dir)
        if not self.storage_dir.exists():
            self.storage_dir.mkdir(parents=True, exist_ok=True)

        self.llm = llm

    def _load_storage(self, pattern) -> List[dict]:
        if not self.storage_dir.exists():
            return []

        results = []
        for p in sorted(self.storage_dir.rglob(pattern)):
            if not p.is_file():
                continue

            try:
                content = p.read_text(encoding="utf-8")
                results.append({
                    "path": str(p.relative_to(self.storage_dir)),
                    "content": content,
                })
            except Exception as e:
                continue

        return results

    def _write_note(self, filename: str, content: str):
        p = self.storage_dir / filename
        p.write_text(content, encoding="utf-8")
        return p

    @abstractmethod
    def remember(self, raw_text: str, metadata: dict = None):
        pass

    @abstractmethod
    def query(self, question: str, k: int = 5) -> List[RetrievalHit]:
        pass
