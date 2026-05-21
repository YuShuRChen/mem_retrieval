from pathlib import Path
from typing import Any, Dict, List

from src.methods.base import Base


class OpenClaw(Base):
    """Stub adapter for the openclaw memory engine.

    The actual engine lives in the sibling .ts files (ported verbatim from
    openclaw/openclaw's packages/memory-host-sdk/src/). It is TypeScript and
    runs on Node — no Python implementation exists yet. Fill in remember/query
    when porting engine-storage.ts + host/internal.ts (markdown chunking,
    cosine retrieval) and host/embeddings.ts (embedding providers).
    """

    def __init__(self, storage_dir: Path, llm=None):
        super().__init__(storage_dir, llm)

    def remember(self, fields: Dict[str, Any]):
        raise NotImplementedError(
            "OpenClaw.remember not implemented. "
            "Port engine-storage.ts (chunkMarkdown, buildFileEntry, hashText) "
            "and write the file via self._write_note(...)."
        )

    def query(self, text: str) -> List[Dict[str, str]]:
        raise NotImplementedError(
            "OpenClaw.query not implemented. "
            "Port host/internal.ts (cosineSimilarity, listMemoryFiles) and "
            "host/embeddings.ts for retrieval; return chat messages like tag_graph does."
        )
