import logging
from datetime import date
from pathlib import Path
from typing import List, Dict

from models import FiveWs, RetrievalHit
from notes import load_notes
from src.methods.tag_graph.graph import GraphEngine
from retrieval import retrieve
from canonical import (
    CATEGORIES,
    filename_for,
    normalize_category,
    topic_id as canonical_topic_id,
)

logger = logging.getLogger("graph-memory")

class MemoryOrchestrator:
    def __init__(self, notes_dir: Path, ontology_path: Path):
        self.notes_dir = notes_dir
        self.ontology_path = ontology_path
        self.engine = GraphEngine()
        self._refresh_engine()

    def _refresh_engine(self):
        """重新讀取磁碟檔案並重建圖譜"""
        if not self.notes_dir.exists():
            self.notes_dir.mkdir(parents=True, exist_ok=True)
        
        notes = load_notes(self.notes_dir)
        ontology_content = ""
        if self.ontology_path.is_file():
            ontology_content = self.ontology_path.read_text(encoding="utf-8")
        
        self.engine.build(notes, ontology_content)
        logger.info(f"Orchestrator: Engine refreshed with {len(notes)} notes.")

    def get_extraction_prompt(self, context_text: str) -> str:
        """Generate a prompt for the LLM to extract 5W information."""
        ontology_tags = self.engine.ontology.get_all_tags()
        
        return f"""
You are a memory extraction expert. Please extract key facts from the conversation below and map them into a 5W (Who, What, When, Where, Why) structure.

Existing Ontology Tags:
{", ".join(ontology_tags)}

Tag format (strict): `#<category>/<Value>` where `<Value>` is title-cased
and uses underscores instead of spaces. Examples: `#who/Michael`,
`#what/Glass_Menagerie`, `#where/Taipei`. Multi-word values stay one tag.

Rules:
1. Who: Participants. Use `#who/Me` for the user; named people use proper-noun casing (`#who/Michael`).
2. What: Core event or theme. Prefer an existing ontology tag; otherwise emit a concise keyword (`#what/Tea`).
3. When: Absolute date `YYYY-MM-DD` or a short relative phrase (`#when/Yesterday`).
4. Where: Location. If unspecified, use "n/a".
5. Why: Motivation. If unspecified, use "n/a".
6. **IMPORTANT**: If a dimension is not mentioned at all, use "n/a" -- never guess.

Conversation Content:
---
{context_text}
---

Return strictly this JSON shape:
{{
  "who": ["#who/Me", "#who/Michael"],
  "what": ["#what/Tea"],
  "when": ["2026-04-29"],
  "where": ["n/a"],
  "why": ["n/a"],
  "summary": "A brief one-sentence summary of this fact"
}}
"""

    def _get_topic_id(self, five_ws: FiveWs) -> str:
        """Stable graph node id derived from 4W (when excluded)."""
        return canonical_topic_id(five_ws)

    def remember(self, extracted_data: Dict):
        """Write or update a memory, funneling all values through the
        shared canonicalizer so extract-side tags match retrieve-side
        tags character-for-character."""

        def safe_get_list(key: str) -> list:
            val = extracted_data.get(key, [])
            if isinstance(val, str):
                return [val]
            # 防止 LLM 回傳 null (None) 導致後續迭代報錯
            return val if val is not None else []
        
        fws = FiveWs(
            who=tuple(normalize_category("who", extracted_data.get("who", []))),
            what=tuple(normalize_category("what", extracted_data.get("what", []))),
            when=tuple(normalize_category("when", extracted_data.get("when", []))),
            where=tuple(normalize_category("where", extracted_data.get("where", []))),
            why=tuple(normalize_category("why", extracted_data.get("why", []))),
        )

        tid = self._get_topic_id(fws)
        summary = extracted_data.get("summary", "New memory unit")

        existing_files = []
        if tid in self.engine.kg:
            for neighbor in self.engine.kg.neighbors(tid):
                if self.engine.kg.nodes[neighbor].get("kind") == "file":
                    existing_files.append(neighbor)

        if existing_files:
            target_file = existing_files[0]
            logger.info(f"Orchestrator: Updating existing memory in {target_file}")
            self._append_to_note(target_file, summary, fws)
        else:
            filename = filename_for(date.today(), fws)
            logger.info(f"Orchestrator: Creating new memory file {filename}")
            self._create_new_note(filename, summary, fws)

        self._refresh_engine()

    def _create_new_note(self, filename: str, content: str, fws: FiveWs):
        """Write a new memory file. Tags use the canonical `#cat/Value` form."""
        path = self.notes_dir / filename
        all_tags = []
        for field in CATEGORIES:
            vals = getattr(fws, field)
            if vals != ("n/a",):
                all_tags.extend(f"#{field}/{v}" for v in vals)

        tag_line = " ".join(all_tags)
        body = f"{tag_line}\n\n{content}\n"
        path.write_text(body, encoding="utf-8")

    def _append_to_note(self, filename: str, new_content: str, fws: FiveWs):
        """更新現有筆記：在末尾追加新資訊"""
        path = self.notes_dir / filename
        if not path.exists(): return
        
        old_body = path.read_text(encoding="utf-8")
        # 簡單的追加邏輯，未來可進化為由 LLM 進行 Smart Merge
        updated_body = f"{old_body.strip()}\n\n[Update {date.today()}]: {new_content}\n"
        path.write_text(updated_body, encoding="utf-8")

    def query(self, prompt: str, k: int = 3) -> List[RetrievalHit]:
        """實作「讀取」：直接封裝檢索邏輯"""
        return retrieve(self.engine.kg, prompt, self.engine.ontology, k)
