import json
import os
import subprocess
import uuid
from pathlib import Path
from typing import List, Optional

from src.llm.base import LLMClient
from src.methods.base import Base
from src.methods.models import RetrievalHit

OPENCLAW_SRC = Path.home() / "openclaw-memory-bench" / "openclaw-src"
FAKE_HOME = Path.home() / "openclaw-memory-bench" / "fakehome"


class OriginalTagGraph(Base):
    def __init__(self, storage_dir: Path, llm: Optional[LLMClient] = None):
        super().__init__(storage_dir, llm)
        self._dirty = True

    def _env(self) -> dict:
        env = os.environ.copy()
        env["HOME"] = str(FAKE_HOME)
        env.pop("XDG_CONFIG_HOME", None)
        env.pop("XDG_DATA_HOME", None)
        env.pop("XDG_STATE_HOME", None)
        return env

    def _sync_if_needed(self):
        if not self._dirty:
            return
        subprocess.run(
            ["pnpm", "exec", "tsx", "bench/sync-cli.ts"],
            cwd=OPENCLAW_SRC, env=self._env(), check=True,
        )
        self._dirty = False

    def remember(self, raw_text: str, metadata: dict = None):
        doc_id = (metadata or {}).get("id") or uuid.uuid4().hex[:12]
        (self.storage_dir / f"{doc_id}.md").write_text(raw_text, encoding="utf-8")
        self._dirty = True

    def query(self, question: str, k: int = 5) -> List[RetrievalHit]:
        self._sync_if_needed()
        proc = subprocess.run(
            ["pnpm", "exec", "tsx", "bench/query-one.ts", question, str(k)],
            cwd=OPENCLAW_SRC, env=self._env(),
            capture_output=True, text=True, check=True,
        )
        hits = json.loads(proc.stdout)
        return [RetrievalHit(path=h["path"], score=h["score"], content=h.get("content", ""))
                for h in hits]