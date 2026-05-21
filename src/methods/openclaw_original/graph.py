from datetime import date
from pathlib import Path
from typing import Any, Dict, List

from openclaw_original.openclaw.methods.tag_graph.graph import TagGraph as OCTagGraph

from src.methods.base import Base


class OpenClawTagGraph(Base):
    """Exposes openclaw_original's TagGraph through mem_retrieval's Base interface."""

    def __init__(self, storage_dir: Path, llm=None):
        super().__init__(storage_dir, llm)
        self._inner = OCTagGraph(storage_dir, llm=llm)

    def remember(self, fields: Dict[str, Any]):
        prompt = fields.get("prompt", "")
        response = fields.get("response", "")
        raw_text = f"{prompt}\n{response}".strip()

        metadata: Dict[str, Any] = {}
        file_date = fields.get("file_date")
        if isinstance(file_date, date):
            metadata["date"] = file_date.isoformat()

        self._inner.remember(raw_text, metadata=metadata)

    def query(self, text: str) -> List[Dict[str, str]]:
        hits = self._inner.query(text, k=5)
        context = "\n\n".join(h.content for h in hits)
        return [
            {"role": "system", "content": "Use the provided context to answer the user's question."},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {text}"},
        ]
