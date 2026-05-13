from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Optional, Union

from src.llm.base import LLMClient, LLMResponse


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
                raise ValueError(f"Failed to load {p}: {e}")

        return results

    def _write_note(self, file_path: Union[str, Path], content: str) -> Path:
        p = Path(file_path)
        if p.is_absolute():
            p = Path(*p.parts[1:])
        resolved_storage_dir = self.storage_dir.resolve()
        target_p = (resolved_storage_dir / p).resolve()
        if not target_p.is_relative_to(resolved_storage_dir):
            raise ValueError(f"Path {target_p} is outside the storage directory")
        target_p.parent.mkdir(parents=True, exist_ok=True)
        target_p.write_text(content, encoding="utf-8")
        return target_p

    @abstractmethod
    def remember(self, raw_text: str, analysis: Optional[LLMResponse] = None):
        """
        Saves the memory
        :param raw_text: text to be remembered
        :param analysis: result of the ingestion prompt
        """
        pass

    @abstractmethod
    def query(self, text: str) -> List[Dict[str, str]]:
        """
        Retrieves context and returns a list of chat messages:
        :param text: reference text to be queried
        :return: [{"role": "system", "content": "Instructions..."}, {"role": "user", "content": "Context + Question"}]
        """
        pass
